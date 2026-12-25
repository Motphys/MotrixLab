# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0
# Adapted from SuperMimic (supermimic_vibed), Copyright (c) 2026 ETH Zurich,
# Chong Zhang. MIT License.

"""World model, policy (goal encoder + shared decoder), and critic.

State semantics and dimensions come from ``WorldStateManager``; action and observation
dimensions come from the assembled task spaces. No robot constants live here.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from motrix_env_core.observations import ObservationGroupSpec
from motrix_rl_supermimic.config import AgentCfg
from motrix_rl_supermimic.imagination import DynamicsProbe, bind_dynamics_probe
from motrix_rl_supermimic.world_state import WorldState, WorldStateManager

__all__ = [
    "Critic",
    "NormStatsView",
    "Policy",
    "PolicyBase",
    "RunningNorm",
    "WorldModel",
    "build_policy",
    "mlp",
    "resolve_amp_dtype",
    "run_mlp",
]


def mlp(
    inp: int, hidden: list[int], out: int, act: type[nn.Module] = nn.ELU, layer_norm: bool = False
) -> nn.Sequential:
    layers: list[nn.Module] = []
    d = inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        """Compile-friendly update preserving live buffer views and the pre-update cap.

        The cap is a tensor gate, avoiding a device-to-host branch. New values
        use the old statistics before any buffer is mutated; a batch crossing
        the cap is still accepted whole.
        """
        x = x.reshape(-1, x.shape[-1]).float()
        n = x.shape[0]
        if n == 0:
            return
        m, v = x.mean(0), x.var(0, unbiased=False)
        active = self.count < self.max_count
        tot = self.count + n
        delta = m - self.mean
        mean = torch.where(active, self.mean + delta * n / tot, self.mean)
        var = torch.where(
            active,
            (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot,
            self.var,
        )
        count = torch.where(active, tot, self.count)
        self.mean.copy_(mean)
        self.var.copy_(var)
        self.count.copy_(count)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self) -> torch.Tensor:
        return torch.sqrt(self.var + self.eps**2)


def resolve_amp_dtype(amp: str) -> torch.dtype | None:
    """Resolve the user-facing precision mode at model construction boundaries."""
    if amp == "none":
        return None
    if amp == "bf16":
        return torch.bfloat16
    raise ValueError(f"Unknown AMP mode {amp!r}; expected 'none' or 'bf16'")


def run_mlp(net: nn.Module, x: torch.Tensor, amp_dtype: torch.dtype | None = None) -> torch.Tensor:
    # Autocast only MLP matmuls; state integration, FK and rewards stay fp32.
    if amp_dtype is None or x.device.type != "cuda":
        return net(x)
    with torch.autocast("cuda", dtype=amp_dtype):
        return net(x).float()


LatentNorm = Literal["none", "running", "ema"]


class LatentAdapter(nn.Module):
    """Normalize input codes and scale increments in the encoder's coordinate system."""

    def __init__(self, dim: int, mode: LatentNorm) -> None:
        super().__init__()
        if mode not in ("none", "running", "ema"):
            raise ValueError(f"Unknown latent_norm {mode!r}")
        self.mode = mode
        self.running = RunningNorm(dim) if dim and mode == "running" else None
        if dim and mode == "ema":
            self.register_buffer("mean", torch.zeros(dim))
            self.register_buffer("std", torch.ones(dim))
            self.register_buffer("increment_scale", torch.ones(dim))

    def observe(self, code: torch.Tensor) -> None:
        if self.running is not None:
            self.running.update(code)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if self.running is not None:
            return self.running(latent)
        if self.mode == "ema":
            return (latent - self.mean) / self.std
        return latent

    def integrate(self, code: torch.Tensor, increment: torch.Tensor) -> torch.Tensor:
        return code + (increment * self.increment_scale if self.mode == "ema" else increment)

    @torch.no_grad()
    def update_window(self, initial: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> None:
        if self.mode != "ema":
            return
        previous = torch.cat((initial[:, None], targets[:, :-1]), 1)
        weights = mask[..., None]
        count = weights.sum().clamp_min(1)
        mean = (targets * weights).sum((0, 1)) / count
        var = ((targets - mean).square() * weights).sum((0, 1)) / (count - 1).clamp_min(1)
        rms = (((targets - previous).square() * weights).sum((0, 1)) / count).sqrt()
        self.mean.lerp_(mean, 0.01)
        self.std.lerp_(var.sqrt().clamp_min(1e-3), 0.01)
        self.increment_scale.lerp_(rms.clamp_min(1e-3), 0.01)


class WorldModel(nn.Module):
    """Learned dynamics over flat states with task-owned state semantics.

    The network predicts normalized codec targets; ``WorldStateManager`` defines feature
    extraction, regression targets, integration and the state-error metric.
    ``context_dim`` includes the probe widths. Callers pass only the normalized
    replay context; probes always read the current state inside the model.
    """

    def __init__(
        self,
        world_state: WorldStateManager,
        context_dim: int,
        hidden: tuple[int, ...] = (2048, 2048, 2048),
        structured: bool = False,
        dt: float = 0.02,
        amp_dtype: torch.dtype | None = None,
        *,
        action_dim: int,
        latent_dim: int = 0,
        latent_norm: LatentNorm = "running",
        probes: tuple[DynamicsProbe, ...] = (),
        context_indices: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.world_state = world_state
        self.probes = probes
        self._probes = tuple(bind_dynamics_probe(probe) for probe in probes)
        self._context_slice: slice | None = None
        context_index: torch.Tensor | None = None
        if context_indices is not None:
            if not context_indices:
                self._context_slice = slice(0, 0)
            elif context_indices == tuple(range(context_indices[0], context_indices[-1] + 1)):
                self._context_slice = slice(context_indices[0], context_indices[-1] + 1)
            else:
                context_index = torch.tensor(context_indices, dtype=torch.long)
        self.register_buffer("context_index", context_index, persistent=False)
        self.amp_dtype = amp_dtype
        self.structured, self.dt = structured, dt
        self.latent_dim = latent_dim
        self.latent = LatentAdapter(latent_dim, latent_norm)
        self.in_dim = world_state.feature_dim + action_dim + context_dim + latent_dim
        self.out_dim = world_state.prediction_dim
        self.net = mlp(self.in_dim, list(hidden), self.out_dim + latent_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        output_norm = []
        for name, term in world_state.terms.items():
            rep = term.representation
            if rep.prediction_dim == 0:
                continue
            nn.init.constant_(self.net[-1].bias[world_state.prediction_slices[name]], rep.initial_bias)
            output_norm.extend([rep.needs_output_norm] * rep.prediction_dim)
        self.register_buffer(
            "output_norm_mask", None if all(output_norm) else torch.tensor(output_norm), persistent=False
        )
        self.in_norm = RunningNorm(self.in_dim - latent_dim)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4)
        # Plain codec delta scale the loss independently of structured targets.
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4)

    def _select_context(self, context: torch.Tensor) -> torch.Tensor:
        if self._context_slice is not None:
            return context[..., self._context_slice]
        if self.context_index is not None:
            return context.index_select(-1, self.context_index)
        return context

    def _inputs(
        self, state: WorldState, features: torch.Tensor, action: torch.Tensor, context: torch.Tensor
    ) -> torch.Tensor:
        # Use the same feature order for real statistics and each imagined step.
        direct = self._select_context(context)
        return torch.cat((features, action, direct, *(probe(state, context) for probe in self._probes)), -1)

    def inputs(self, state: torch.Tensor, action: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        current = self.world_state.unpack(state)
        return self._inputs(current, self.world_state.features(current), action, context)

    def delta(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        return self.world_state.delta(self.world_state.unpack(state), self.world_state.unpack(next_state))

    def targets(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        return self.world_state.targets(
            self.world_state.unpack(state), self.world_state.unpack(next_state), structured=self.structured, dt=self.dt
        )

    @torch.no_grad()
    def update_norms(
        self,
        state: torch.Tensor,
        next_state: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        latent: torch.Tensor | None = None,
    ) -> None:
        """Share transition decoding across valid dynamics samples."""
        current = self.world_state.unpack(state)
        statistics = self.world_state.statistics(
            current, self.world_state.unpack(next_state), structured=self.structured, dt=self.dt
        )
        self.in_norm.update(self._inputs(current, statistics.features, action, context))
        self.out_norm.update(statistics.targets)
        self.inc_norm.update(statistics.delta)
        if latent is not None:
            self.latent.observe(latent)

    def compile_norm_updates(self) -> None:
        """Opt this CUDA model into per-transition, full-graph norm updates.

        Install before capture or measurement. Compilation is lazy and executing
        warmup updates changes live statistics; the caller owns their restoration.
        Only the normalizer-update method is compiled, not the model.
        Context retains the same already-normalized semantics as eager updates.
        """
        if self.in_norm.mean.device.type != "cuda":
            raise ValueError("Compiled world-model normalizer updates require CUDA")
        self.update_norms = torch.compile(self.update_norms, fullgraph=True, dynamic=False)

    def predict(self, features: torch.Tensor, action: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Predict physical targets from precomputed features and context."""
        return self._predict(torch.cat((features, action, context), -1), None)[0]

    def _predict(
        self, inputs: torch.Tensor, latent: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        inputs = self.in_norm(inputs)
        if latent is not None:
            inputs = torch.cat((inputs, self.latent(latent)), -1)
        out = run_mlp(self.net, inputs, self.amp_dtype)
        raw = out[..., : self.out_dim]
        prediction = raw * self.out_norm.std() + self.out_norm.mean
        if self.output_norm_mask is not None:
            prediction = torch.where(self.output_norm_mask, prediction, raw)
        if latent is not None:
            latent = self.latent.integrate(latent, out[..., self.out_dim :])
        return prediction, latent, raw

    def transition(
        self, state: WorldState, action: torch.Tensor, context: torch.Tensor, latent: torch.Tensor | None = None
    ) -> tuple[WorldState, torch.Tensor | None, torch.Tensor]:
        """Advance all state terms and the optional code, retaining predictor outputs for supervision."""
        inputs = self._inputs(state, self.world_state.features(state), action, context)
        prediction, latent, raw = self._predict(inputs, latent)
        state = self.world_state.integrate(
            state, prediction, action=action, context=context, structured=self.structured, dt=self.dt
        )
        return state, latent, raw

    def step(self, state: torch.Tensor, action: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.world_state.pack(self.advance(self.world_state.unpack(state), action, context))

    def advance(self, state: WorldState, action: torch.Tensor, context: torch.Tensor) -> WorldState:
        return self.transition(state, action, context)[0]

    def forward(self, state: torch.Tensor, action: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.step(state, action, context)

    def state_error(self, prediction: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        return self.world_state.error(self.world_state.unpack(prediction), self.world_state.unpack(truth))


class PolicyBase(nn.Module):
    """Policy interface shared by training, snapshot publication and inference.

    The collector receives parameters and declared normalizers. Other policy
    buffers must be constant and reproducible from the task configuration.
    """

    # Only policies using Muon need to identify the MLPs whose hidden weights it updates.
    muon_mlps: tuple[nn.Module, ...] = ()

    def __init__(self, obs_dim: int, goal_dim: int) -> None:
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.goal_norm = RunningNorm(goal_dim)

    def normalizers(self) -> dict[str, RunningNorm]:
        return {"obs_norm": self.obs_norm, "goal_norm": self.goal_norm}

    def encode_goal(self, goal: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward_with_aux(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        z: torch.Tensor | None = None,
        latent: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(actions, auxiliary_loss)`` for one imagined policy step."""
        action = self(obs_hist, goal, z) if latent is None else self(obs_hist, goal, z, latent=latent)
        return action, obs_hist.new_zeros(())

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        z: torch.Tensor | None = None,
        latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError


class Policy(PolicyBase):
    """a = dec(enc(g), o_{t-h+1:t}); deterministic, latent z bounded by tanh."""

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        action_dim: int,
        hist: int,
        z_dim: int = 32,
        hidden: tuple[int, ...] = (2048, 1024, 512, 256),
        reference_action: nn.Module | None = None,
        amp_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(obs_dim, goal_dim)
        self.hist = hist
        self.amp_dtype = amp_dtype
        # Task-supplied frozen base-action module; the policy output becomes a
        # residual on top of it. Its buffers follow .to(device/dtype).
        self.reference_action = reference_action
        self.enc = mlp(goal_dim, list(hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist, list(hidden), action_dim)
        self.muon_mlps = (self.enc, self.dec)
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()

    def encode_goal(self, goal: torch.Tensor) -> torch.Tensor:
        """Encode one or many goals; the last axis is the goal feature width."""
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal), self.amp_dtype))

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """obs_hist: (B, hist, obs_dim) noisy observations, newest last."""
        z = self.encode_goal(goal) if z is None else z
        o = self.obs_norm(obs_hist).flatten(-2)
        correction = run_mlp(self.dec, torch.cat((z, o), -1), self.amp_dtype)
        if self.reference_action is None:
            return correction
        return self.reference_action(goal) + correction


def build_policy(
    cfg: AgentCfg,
    obs_dim: int,
    goal_dim: int,
    action_dim: int,
    device: str,
    *,
    observation_spec: ObservationGroupSpec,
    reference_action: nn.Module | None = None,
    amp_dtype: torch.dtype | None = None,
) -> Policy:
    kw = {"hidden": (cfg.hidden,) * 2} if cfg.hidden else {}
    return Policy(
        obs_dim,
        goal_dim,
        action_dim,
        hist=observation_spec.history_length,
        z_dim=cfg.z_dim,
        reference_action=reference_action,
        amp_dtype=amp_dtype,
        **kw,
    ).to(device)


class Critic(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (256, 128), amp_dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.amp_dtype = amp_dtype
        self.net = mlp(in_dim, list(hidden), 1)
        self.norm = RunningNorm(in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.net, self.norm(x), self.amp_dtype).squeeze(-1)


class NormStatsView:
    """Transport adapter mapping :class:`RunningNorm` to the weight channel's
    ``_mean``/``_std``/``_var``/``count`` attribute contract.

    ``_mean``/``_var`` are live buffer views (writes land in the normalizer);
    ``_std`` is derived, so the receiver's ``_std.copy_`` is intentionally a
    no-op — inference recomputes it from ``var``.
    """

    def __init__(self, norm: RunningNorm) -> None:
        self._norm = norm
        # Receiver writes derived stats through this throwaway slot; inference
        # recomputes std from var, so its content is never read.
        self._std_slot = torch.empty(1, norm.mean.shape[-1], device="cpu")

    @property
    def _mean(self) -> torch.Tensor:
        return self._norm.mean.reshape(1, -1)

    @property
    def _std(self) -> torch.Tensor:
        return self._std_slot

    @property
    def _var(self) -> torch.Tensor:
        return self._norm.var.reshape(1, -1)

    @property
    def count(self) -> torch.Tensor:
        return self._norm.count
