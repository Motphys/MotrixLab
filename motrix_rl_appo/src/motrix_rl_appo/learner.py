# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Fixed-chunk multi-epoch APPO optimization with a frozen target snapshot."""

import math
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import TypedDict

import torch

from motrix_rl_appo.config import AppoCfg
from motrix_rl_appo.execution import METRIC_NAMES, MinibatchExecution
from motrix_rl_appo.networks import EmpiricalNormalization, RecurrentActor, build_actor, build_critic
from motrix_rl_appo.vtrace import compute_vtrace_targets


@dataclass
class PreparedBatch:
    """Detached targets of a feed-forward actor: one flattened row per transition."""

    obs: torch.Tensor
    critic_obs: torch.Tensor
    actions: torch.Tensor
    behaviour_logp: torch.Tensor
    target_logp: torch.Tensor
    values: torch.Tensor
    returns: torch.Tensor
    advantages: torch.Tensor
    old_mean: torch.Tensor
    old_std: torch.Tensor


@dataclass
class PreparedSequenceBatch(PreparedBatch):
    """Targets of a recurrent actor: ``[time, lanes]`` sequences plus the chunk-start memory."""

    initial_hidden: torch.Tensor
    dones: torch.Tensor


class LearnerState(TypedDict):
    actor: dict[str, torch.Tensor]
    critic: dict[str, torch.Tensor]
    target_actor: dict[str, torch.Tensor]
    optimizer: dict
    update_count: int
    global_step: int


class APPOLearner:
    def __init__(
        self, cfg: AppoCfg, obs_dim: int, critic_dim: int, action_dim: int, device: str | torch.device
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.actor = build_actor(cfg.actor, obs_dim, action_dim).to(self.device)
        self.critic = build_critic(cfg.critic, critic_dim).to(self.device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False).eval()
        if isinstance(self.target_actor, RecurrentActor):
            self.target_actor.gru.flatten_parameters()
        parameters = list(self.actor.parameters()) + list(self.critic.parameters())
        algorithm = cfg.algorithm
        if algorithm.execution == "cuda_graph" and self.device.type != "cuda":
            raise ValueError("cuda_graph execution requires a CUDA learner device")
        self.learning_rate = torch.tensor(algorithm.learning_rate, device=self.device)
        self.optimizer = torch.optim.Adam(
            parameters,
            lr=self.learning_rate,
            fused=algorithm.fused_optimizer,
            foreach=not algorithm.fused_optimizer and self.device.type == "cuda",
            capturable=self.device.type == "cuda",
        )
        self.execution = MinibatchExecution(self.actor, self.critic, self.optimizer, algorithm)
        self.update_count = 0
        self.global_step = 0

    @torch.no_grad()
    def process(self, batch: Mapping[str, torch.Tensor]) -> PreparedBatch:
        """Prepare detached targets without changing either inference snapshot."""
        data = {name: tensor.to(self.device) for name, tensor in batch.items()}
        obs, critic_obs = data["obs"], data["critic_obs"]
        values = self.critic(critic_obs)
        bootstrap = self.critic(data["last_critic_obs"])
        dones = data["dones"].bool()
        recurrent = self.actor.is_recurrent
        if recurrent:
            # Replay the same chunk-start behaviour memory for both snapshots.
            # No gradients or hidden state cross the transport boundary.
            hidden = data["initial_hidden"].detach()
            target_mean, target_std = self.target_actor.sequence_params(obs, hidden, dones)
            old_mean, old_std = self.actor.sequence_params(obs, hidden, dones)
        else:
            target_mean, target_std = self.target_actor.distribution_params(obs)
            old_mean, old_std = self.actor.distribution_params(obs)
        target_logp = (
            -(data["actions"] - target_mean).square() / (2 * target_std.square())
            - target_std.log()
            - math.log(math.sqrt(2 * math.pi))
        ).sum(-1)
        algorithm = self.cfg.algorithm
        trace = compute_vtrace_targets(
            data["rewards"],
            algorithm.gamma * (~dones).float(),
            values,
            bootstrap,
            target_logp,
            data["behaviour_logp"],
            algorithm.rho_clip,
            algorithm.c_clip,
            algorithm.pg_rho_clip,
        )
        advantages = trace.advantages.flatten() if not recurrent else trace.advantages
        if algorithm.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std(correction=0) + 1e-8)
        old_std = old_std.expand_as(old_mean)

        def layout(tensor: torch.Tensor) -> torch.Tensor:
            # Recurrent targets keep their time axis so a minibatch is a whole sequence.
            return tensor if recurrent else tensor.flatten(0, 1)

        fields = dict(
            obs=layout(obs),
            critic_obs=layout(critic_obs),
            actions=layout(data["actions"]),
            behaviour_logp=layout(data["behaviour_logp"]),
            target_logp=layout(target_logp),
            values=layout(values),
            returns=layout(trace.values),
            advantages=advantages,
            old_mean=layout(old_mean),
            old_std=layout(old_std),
        )
        if recurrent:
            return PreparedSequenceBatch(**fields, initial_hidden=hidden, dones=dones)
        return PreparedBatch(**fields)

    def update(self, batch: Mapping[str, torch.Tensor]) -> dict[str, float]:
        sample_count = batch["rewards"].numel()
        algorithm = self.cfg.algorithm
        if algorithm.num_mini_batches > sample_count:
            raise ValueError("num_mini_batches cannot exceed the number of rollout transitions")
        if self.actor.is_recurrent and algorithm.num_mini_batches > batch["rewards"].shape[1]:
            raise ValueError("GRU num_mini_batches cannot exceed the number of environments")
        groups = batch["rewards"].shape[1] if self.actor.is_recurrent else sample_count
        if algorithm.execution == "cuda_graph" and groups % algorithm.num_mini_batches:
            raise ValueError("cuda_graph requires equally sized minibatches")
        prepared = self.process(batch)
        totals, updates = self._optimize(prepared)
        # Keep policy coordinates fixed throughout optimization. New sample
        # moments become part of the next published actor/critic snapshot.
        if isinstance(self.actor.obs_normalizer, EmpiricalNormalization):
            self.actor.obs_normalizer.update(prepared.obs)
        if isinstance(self.critic.obs_normalizer, EmpiricalNormalization):
            self.critic.obs_normalizer.update(prepared.critic_obs)
        self.update_count += 1
        self.global_step += sample_count
        # Parameters AND normalization buffers form one immutable target version.
        if self.update_count % algorithm.target_update_interval == 0:
            self.target_actor.load_state_dict(self.actor.state_dict())
        diagnostics = torch.stack(
            (
                self.learning_rate,
                (prepared.target_logp - prepared.behaviour_logp)
                .clamp(max=math.log(algorithm.pg_rho_clip))
                .exp()
                .mean(),
                ((prepared.behaviour_logp - prepared.target_logp) > math.log(algorithm.worker_target_clip))
                .float()
                .mean(),
            )
        )
        # One host transfer per update, never one synchronization per minibatch.
        values = torch.cat((totals / updates, diagnostics)).detach().cpu().tolist()
        return dict(zip((*METRIC_NAMES, "learning_rate", "pg_rho", "worker_cap_fraction"), values, strict=True))

    def _optimize(self, prepared: PreparedBatch) -> tuple[torch.Tensor, int]:
        algorithm = self.cfg.algorithm
        totals = torch.zeros(len(METRIC_NAMES), device=self.device)
        updates = 0
        tensors = (
            prepared.obs,
            prepared.critic_obs,
            prepared.actions,
            prepared.behaviour_logp,
            prepared.target_logp,
            prepared.values,
            prepared.returns,
            prepared.advantages,
            prepared.old_mean,
            prepared.old_std,
        )
        sequences = isinstance(prepared, PreparedSequenceBatch)
        groups = prepared.dones.shape[1] if sequences else prepared.obs.shape[0]
        graph_sequences = sequences and algorithm.execution == "cuda_graph"
        if graph_sequences:
            counts = prepared.dones[:-1].sum(dim=0)
        for _ in range(algorithm.num_learning_epochs):
            indices = torch.randperm(groups, device=self.device)
            if graph_sequences:
                # Check capacity once per epoch, not once per minibatch.
                batches = indices.view(algorithm.num_mini_batches, -1)
                overflow = (counts[batches].sum(1) > batches.shape[1]).tolist()
            for index, ids in enumerate(indices.tensor_split(algorithm.num_mini_batches)):
                if sequences:
                    # Shuffle lanes, never timesteps: one truncated BPTT window per lane.
                    inputs = tuple(tensor[:, ids] for tensor in tensors) + (
                        prepared.initial_hidden[ids],
                        prepared.dones[:, ids],
                    )
                    if graph_sequences and overflow[index]:
                        totals.add_(self.execution.dense_step(inputs))
                    else:
                        totals.add_(self.execution(inputs))
                else:
                    totals.add_(self.execution(tuple(tensor[ids] for tensor in tensors)))
                updates += 1
        return totals, updates

    def state_dict(self) -> LearnerState:
        return LearnerState(
            actor=self.actor.state_dict(),
            critic=self.critic.state_dict(),
            target_actor=self.target_actor.state_dict(),
            optimizer=self.optimizer.state_dict(),
            update_count=self.update_count,
            global_step=self.global_step,
        )

    def load_state_dict(self, state: LearnerState) -> None:
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.target_actor.load_state_dict(state["target_actor"])
        # Loading Adam replaces storage. Discard captured pointers before load,
        # then retain this learner's execution settings, not the saved mode's.
        self.execution = MinibatchExecution(self.actor, self.critic, self.optimizer, self.cfg.algorithm)
        self.optimizer.load_state_dict(deepcopy(state["optimizer"]))
        for group in self.optimizer.param_groups:
            self.learning_rate.copy_(group["lr"])
            group["lr"] = self.learning_rate
            group["fused"] = self.cfg.algorithm.fused_optimizer
            group["capturable"] = self.device.type == "cuda"
            group["foreach"] = not self.cfg.algorithm.fused_optimizer and self.device.type == "cuda"
        # Fused Adam keeps its step counters on the parameter device, including
        # MPS. Only the non-capturable, non-fused path uses CPU counters.
        step_device = self.device if self.device.type == "cuda" or self.cfg.algorithm.fused_optimizer else "cpu"
        for optimizer_state in self.optimizer.state.values():
            optimizer_state["step"] = optimizer_state["step"].to(step_device)
        self.update_count = state["update_count"]
        self.global_step = state["global_step"]
