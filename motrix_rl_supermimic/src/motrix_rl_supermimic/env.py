# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Task configuration and collector composition for ordinary Manager environments."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import copy
from pathlib import Path

import torch
from gymnasium.spaces import Box

from motrix_env_core.array.env import ArrayEnvState
from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionTermLayout
from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.env import ManagerBasedEnvCfg, ManagerEnv
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ObservationTermCfg
from motrix_env_core.manager.parameter_tree import iter_parameter_leaves
from motrix_env_core.manager.resolver import ManagerTermResolver
from motrix_env_core.manager.terminations import TerminationTermCfg
from motrix_env_core.observations import ObservationGroupSpec
from motrix_env_core.renderer import RecordConfig
from motrix_env_core.sim.read import SimDataQuery
from motrix_rl_supermimic.config import AgentCfg
from motrix_rl_supermimic.imagination import ImaginationCfg
from motrix_rl_supermimic.networks import PolicyBase, build_policy
from motrix_rl_supermimic.perception import PerceptionCfg, Raw, sensor_history
from motrix_rl_supermimic.recorder import TransitionRecorder
from motrix_rl_supermimic.reference_command import ReferenceCommand
from motrix_rl_supermimic.world_context import WorldContext, WorldContextTermCfg
from motrix_rl_supermimic.world_state import StateTermCfg, WorldStateManager


@configclass
class SuperMimicEnvCfg(ManagerBasedEnvCfg):
    """Manager task declarations with a simulator-free analytic execution path.

    The first version supports the existing +1 reference-frame progression;
    physical derived inputs (e.g. FK) are explicit pure functions in head code.
    No arbitrary simulator query is silently synthesized for imagination.
    """

    reference_command: str = "reference"
    world_model_context: dict[str, WorldContextTermCfg] = {}
    world_model_state: dict[str, StateTermCfg] = {}
    imagination: ImaginationCfg | None = None
    soft_termination: TerminationTermCfg | None = None
    goal_frames: int = 10
    perception: PerceptionCfg | None = None
    clamp_policy_actions: bool = False

    def build_policy(
        self,
        agent: AgentCfg,
        policy: ObservationGroupSpec,
        goal_dim: int,
        action_dim: int,
        amp_dtype: torch.dtype | None,
    ) -> PolicyBase:
        """Construct the same actor for learning, collection and playback."""
        latent_dim = agent.perception_latent_dim if self.perception is not None else 0
        latent_hist = self.perception.history_length(policy.history_length) if self.perception is not None else 0
        return build_policy(
            agent,
            policy.frame_space.shape[0],
            goal_dim,
            action_dim,
            "cpu",
            observation_spec=policy,
            latent_dim=latent_dim,
            latent_hist=latent_hist,
            reference_action=self.reference_action() if agent.pi_ref_skip else None,
            amp_dtype=amp_dtype,
        )

    def build_action_clamp(
        self, space: Box, device: str | torch.device, *, fallback_limit: float | None = None
    ) -> Callable[[torch.Tensor], torch.Tensor]:
        """Bind task bounds once, retaining the collector's safety limit when task clamping is off."""
        if self.clamp_policy_actions:
            lower = torch.as_tensor(space.low, device=device)
            upper = torch.as_tensor(space.high, device=device)
            return lambda action: action.float().clamp(lower, upper)
        if fallback_limit is not None:
            return lambda action: action.clamp(-fallback_limit, fallback_limit)
        return lambda action: action

    def validate_goal_frames(self) -> None:
        """Validate the task horizon before real or imagined term construction."""
        if type(self.goal_frames) is not int or self.goal_frames <= 0:
            raise ValueError("MBRL goal_frames must be a positive integer")

    def reference_action(self) -> torch.nn.Module | None:
        """Build the optional reference policy without loading task runtime data."""
        return None

    def for_collection(self) -> SuperMimicEnvCfg:
        """Derive the real collector's policy/goal observation projection.

        The environment publishes policy frames and goals; the collector owns
        online policy history. Value observations belong to the learner's full
        imagined task. Reset and final observations use this same projection;
        callers independently choose whether to request final observations.
        The build spec subsequently copies this config before runtime assembly.
        """
        cfg = copy(self)
        groups = self.observation_group_cfgs()
        term_groups = self.observation_cfgs()
        if self.perception is not None:
            # Projection erases the history that Manager will publish during play.
            def history(name: str) -> int:
                group = groups[name]
                terms = term_groups[name]
                if isinstance(group, ManagerObservationGroupCfg) and group.history_length is not None:
                    layouts = {(group.history_length, group.flatten_history_dim)}
                else:
                    layouts = {(term.history_length, term.flatten_history_dim) for term in terms.values()}
                if len(terms) > 1 and any(length > 1 and flat for length, flat in layouts):
                    raise ValueError(f"Observation group {name!r} requires frame-major history")
                lengths = {max(1, length) for length, _ in layouts}
                if len(lengths) != 1:
                    raise ValueError(f"Observation group {name!r} requires a uniform history length")
                return lengths.pop()

            policy_history = history("policy")
            expected_history = self.perception.history_length(policy_history)
            for name in self.perception.inference_fields:
                obs_history = history(name)
                if self.perception.history_mode == "all" and obs_history != expected_history:
                    raise ValueError(
                        f"Perception observation {name!r} must match policy history_length={expected_history}"
                    )

        cfg.observations = {
            "policy": self._collector_frame_group(groups["policy"], term_groups["policy"]),
            "goal": groups["goal"],
        }
        if self.perception is not None:
            for field in self.perception.storage_fields:
                name = field.name
                cfg.observations[name] = self._collector_frame_group(groups[name], term_groups[name])
        return cfg

    @staticmethod
    def _collector_frame_group(
        source: ManagerObservationGroupCfg | dict[str, ObservationTermCfg],
        terms: dict[str, ObservationTermCfg],
    ) -> ManagerObservationGroupCfg | dict[str, ObservationTermCfg]:
        if isinstance(source, ManagerObservationGroupCfg):
            frames = copy(source)
            frames.terms = source.terms.copy()
            if source.history_length is not None:
                frames.history_length = 1
                if source.history_length == 0:
                    frames.flatten_history_dim = True
                return frames
        else:
            frames = {}

        for name, term in terms.items():
            frame = copy(term)
            frame.history_length = 1
            # Match the published layout of terms that originally had no time axis.
            frame.flatten_history_dim = term.flatten_history_dim if term.history_length else True
            if isinstance(frames, ManagerObservationGroupCfg):
                frames.terms[name] = frame
            else:
                frames[name] = frame
        return frames

    def for_checkpoint(self, checkpoint: Mapping[str, object]) -> SuperMimicEnvCfg:
        """Resolve task-specific replay settings saved with a trained policy."""
        return self

    def for_imagined(self) -> SuperMimicEnvCfg:
        """Return the config variant used to assemble the imagined program."""
        return self

    def export_final_policy(self, run_dir: Path) -> None:
        """Optionally export a task-specific policy after successful training."""


class TransitionCapture:
    """Compiled transition-endpoint capture attached to one Manager task build."""

    def __init__(
        self,
        ctx: ManagerContext,
        sim_states: Mapping[str, torch.Tensor],
        context_sim_states: Mapping[SimDataQuery, torch.Tensor],
        world_state: WorldStateManager,
        world_context: WorldContext,
        recorder: TransitionRecorder,
        reference: ReferenceCommand,
        action_layout: tuple[ActionTermLayout, ...],
    ) -> None:
        self._ctx = ctx
        self._sim_states = sim_states
        self._context_sim_states = context_sim_states
        self._world_state = world_state
        self._world_context = world_context
        self._recorder = recorder
        self._reference = reference
        self._action_layout = action_layout
        self.begin = torch.compile(self._capture_begin, dynamic=False)
        self.actions = torch.compile(self._capture_actions, dynamic=False)
        self.end = torch.compile(self._capture_end, dynamic=False)

    def _capture_begin(self) -> None:
        self._world_state.capture(self._recorder.s, sim_states=self._sim_states)
        self._world_context.capture(self._ctx, self._recorder.context, sim_states=self._context_sim_states)
        self._recorder.frame.copy_(self._reference.frame)

    def _capture_actions(self) -> None:
        for entry in self._action_layout:
            term = self._ctx.actions[entry.name]
            self._recorder.action[:, entry.input_slice].copy_(term.current())
            self._recorder.previous[:, entry.input_slice].copy_(term.previous())

    def _capture_end(self) -> None:
        self._world_state.capture(self._recorder.s1, sim_states=self._sim_states)


class SuperMimicEnv(ManagerEnv):
    """Manager environment owning transition capture and dispatch to task terms."""

    def __init__(
        self,
        cfg: SuperMimicEnvCfg | None = None,
        num_envs: int = 1,
        backend: str | None = None,
        seed: int | None = None,
        *,
        headless: bool = False,
        record: RecordConfig | None = None,
    ) -> None:
        if cfg is None or not isinstance(cfg, SuperMimicEnvCfg):
            raise TypeError("SuperMimicEnv requires a Manager task configuration inheriting SuperMimicEnvCfg")
        cfg.validate_goal_frames()
        super().__init__(cfg, num_envs, backend, seed, headless=headless, record=record)
        if not cfg.world_model_state:
            raise TypeError("SuperMimicEnv requires world-model state terms")
        reference = self.command_terms[cfg.reference_command]
        if not isinstance(reference, ReferenceCommand):
            raise TypeError("MBRL reference_command must select a ReferenceCommand")
        if reference.frame.shape != (num_envs,) or reference.frame.dtype != torch.long:
            raise ValueError("ReferenceCommand.frame must be an int64 tensor with shape (num_envs,)")
        self._reference_command = reference
        self._reset_frames: list[tuple[torch.Tensor, Raw]] | None = None
        self._transition_capture: TransitionCapture | None = None

    def _build_managers(self, cfg: SuperMimicEnvCfg) -> None:
        super()._build_managers(cfg)
        build = self._build_context()
        self._world_state = WorldStateManager({name: term(build) for name, term in cfg.world_model_state.items()})
        self._world_context = WorldContext({name: term(build) for name, term in cfg.world_model_context.items()})

    def _additional_simulator_inputs(self) -> tuple[SimDataQuery, ...]:
        return (
            tuple(
                leaf
                for term in self.world_state.terms.values()
                for value in (*term.args, term.kwargs)
                for _, leaf in iter_parameter_leaves(value, path="world_state")
                if isinstance(leaf, SimDataQuery)
            )
            + tuple(query for term in self.world_context.terms.values() for query in term.sim_queries.values())
            + (self.cfg.perception.queries if self.cfg.perception is not None else ())
        )

    @property
    def world_state(self) -> WorldStateManager:
        return self._world_state

    @property
    def world_context(self) -> WorldContext:
        return self._world_context

    def _finalize_initial_state(self) -> None:
        super()._finalize_initial_state()
        perception = self.cfg.perception
        self._sensor_fields = perception.storage_fields if perception is not None else ()
        if perception is not None:
            for field in self._sensor_fields:
                group = self.observation_spec[field.name]
                if math.prod(group.frame_space.shape) != field.per_env_numel or (
                    field.name in perception.inference_fields
                    and perception.history_mode == "all"
                    and group.history_length != self.observation_spec.policy.history_length
                ):
                    raise ValueError(
                        f"Perception observation {field.name!r} does not match its frame or history layout"
                    )
        goal = self.observation_spec["goal"]
        if len(goal.space.shape) != 1 or any(
            term.history_length > 1 for term in self._observation_manager.groups["goal"].terms
        ):
            raise ValueError("MBRL goal observation must be flat without temporal history")
        self._recorder = TransitionRecorder.create(
            self.num_envs,
            device=self.device,
            state_dim=self.world_state.size,
            context_dim=self.world_context.size,
            action_dim=self.action_space.shape[0],
        )
        self.world_state.resolve_capture(ManagerTermResolver(self._term_query_keys, self._resolved_sim_model_params))
        self._frames = {}
        self._next_frames = {}
        self._reset_frames = None
        if perception is not None:
            self._sensor_views = {q: self._sim_reads.view(self._term_query_keys[q]) for q in perception.queries}
            self._frames = {
                f.name: torch.empty((self.num_envs, *f.per_env_shape), device=self.device, dtype=f.dtype)
                for f in self._sensor_fields
            }
            self._next_frames = {k: torch.empty_like(x) for k, x in self._frames.items()}
        self._transition_capture = TransitionCapture(
            self._compiled_manager_program.context,
            self._compiled_manager_program.sim_states,
            {
                query: self._sim_reads.view(self._term_query_keys[query])
                for term in self.world_context.terms.values()
                for query in term.sim_queries.values()
            },
            self.world_state,
            self.world_context,
            self._recorder,
            self._reference_command,
            self._action_manager.layout,
        )

    def _pre_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        self._transition_capture.begin()
        if self._frames:
            for key, frames in sensor_history(state.obs.groups, self._sensor_fields).items():
                self._frames[key].copy_(frames[:, -1])
        self._recorder.episode_step.copy_(state.episode_steps)

    def _post_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        self._transition_capture.actions()

    def _post_physics(self, state: ArrayEnvState) -> None:
        self._transition_capture.end()
        if self._frames:
            self._reset_frames = []

    def _reset_sim_rows(self, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        if self._reset_frames is not None:
            rows = env_ids
            if self._final_obs is not None:
                final = self._final_obs
                frames = sensor_history(final.obs.groups, self._sensor_fields)
                self._reset_frames.append((final.env_ids, {k: x[:, -1] for k, x in frames.items()}))
                rows = env_ids[~self._truncated[env_ids]]
            if rows.numel():
                captured = self.cfg.perception.capture_rows(self._sensor_views, rows)
                # A task may return borrowed views. The simulator mutates them during reset.
                owned = {}
                for f in self._sensor_fields:
                    x = captured[f.name]
                    if x.shape != (len(rows), *f.per_env_shape):
                        raise ValueError(f"Capture of {f.name!r} requires compact rows of shape {f.per_env_shape}")
                    owned[f.name] = x.to(dtype=f.dtype, copy=True)
                self._reset_frames.append((rows, owned))
        super()._reset_sim_rows(env_ids, episode_reset)

    def compute_observation(self, state: ArrayEnvState) -> None:
        super().compute_observation(state)
        if self._reset_frames is not None:
            for k, x in sensor_history(state.obs.groups, self._sensor_fields).items():
                target = self._next_frames[k]
                target.copy_(x[:, -1])
                for rows, terminal in self._reset_frames:
                    target[rows] = terminal[k].to(target.dtype)
            self._reset_frames = None

    def snapshot_transition(self, result: ArrayEnvState) -> dict[str, torch.Tensor]:
        """Export owned endpoints including the pre-reset successor of each reset row."""
        transition = self._recorder.snapshot(result)
        transition.update({k: x.clone() for k, x in self._frames.items()})
        transition.update({"next_" + k: x.clone() for k, x in self._next_frames.items()})
        return transition
