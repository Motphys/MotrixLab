# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import field
from time import perf_counter
from typing import TYPE_CHECKING, Any, TypeVar

import gymnasium as gym
import torch

from motrix_env_core.array.env import ArrayEnv, ArrayEnvState, EnvCfgType, FinalObs
from motrix_env_core.base import EnvCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.actions import ActionCfg, ActionManager, ManagerActionsCfg
from motrix_env_core.manager.commands import CommandCfg, CommandManager, CommandTerm, ManagerCommandsCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.events import EventCfg, EventManager, ManagerEventsCfg
from motrix_env_core.manager.kernel import EvaluationOutputs
from motrix_env_core.manager.observations import (
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ObservationGroupEntry,
    ObservationManager,
    ObservationTermCfg,
    assemble_observation_terms,
    create_observation_groups,
)
from motrix_env_core.manager.rewards import ManagerRewardsCfg, RewardManager, RewardTermCfg
from motrix_env_core.manager.sim_reset import ResetManager, ResetTerm
from motrix_env_core.manager.terminations import (
    ManagerTerminationsCfg,
    TerminationManager,
    TerminationTermCfg,
)
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.sim import (
    ModelQuery,
    ReadProgram,
    SimDataQuery,
    SimQueriesCfg,
)
from motrix_env_core.sim.backend import RecordConfig, RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.write import SimWrite, WriteProgram

if TYPE_CHECKING:
    from motrix_env_core.manager.resolver import ManagerLayout, ResolvedManagerProgram
    from motrix_env_core.torch_manager.runtime import ManagerKernels

_Q = TypeVar("_Q")

logger = logging.getLogger(__name__)


def _validate_reset_ids(env_ids: torch.Tensor, label: str) -> torch.Tensor:
    """Validate one public reset id tensor before it enters the reset pipeline."""
    if not isinstance(env_ids, torch.Tensor):
        raise TypeError(
            f"ManagerEnv.reset {label} must be a torch integer tensor, got {type(env_ids).__name__}; "
            "use torch.tensor([...], dtype=torch.long)."
        )
    if env_ids.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise TypeError(
            f"ManagerEnv.reset {label} must have an integer dtype, got {env_ids.dtype}; "
            "use torch.tensor([...], dtype=torch.long)."
        )
    return env_ids


def _merge_query_declarations(
    declared: dict[str, _Q],
    required: Iterable[tuple[str, str, _Q]],
    *,
    label: str,
) -> dict[str, _Q]:
    """Merge query declarations from all sources.

    Declarations sharing a key are allowed only when their query definitions are
    equal. Equal declarations collapse to one query; any unequal declarations
    fail with the key and the contributing sources. This applies uniformly to
    task-owned and observation-term-owned declarations.
    """
    by_key: dict[str, list[tuple[str, _Q]]] = {key: [("task queries", query)] for key, query in declared.items()}
    for source, key, query in required:
        by_key.setdefault(key, []).append((source, query))

    merged = {}
    for key, contributors in by_key.items():
        first_source, first = contributors[0]
        for other_source, other in contributors[1:]:
            if other != first:
                sources = ", ".join(source for source, _ in contributors)
                raise ValueError(
                    f"{label} query key {key!r} has unequal declarations from [{sources}]: "
                    f"{first_source}={first!r}, {other_source}={other!r}."
                )
        merged[key] = first
    return merged


@configclass
class ManagerBasedEnvCfg(EnvCfg):
    """Complete environment config with manager groups at the top level."""

    backend: str | None = None
    # OmegaConf cannot represent unions of native groups and dictionaries.
    # Tasks using a different supported group form override its concrete annotation.
    commands: dict[str, CommandCfg | None] = field(default_factory=dict)
    events: dict[str, EventCfg | None] = field(default_factory=dict)
    actions: dict[str, ActionCfg | None] = field(default_factory=dict)
    queries: SimQueriesCfg = SimQueriesCfg()
    observations: (
        ManagerObservationsCfg | dict[str, ManagerObservationGroupCfg | dict[str, ObservationTermCfg | None] | None]
    ) = field(default_factory=dict)
    rewards: dict[str, RewardTermCfg | None] = field(default_factory=dict)
    terminations: dict[str, TerminationTermCfg | None] = field(default_factory=dict)

    def command_cfgs(self) -> dict[str, CommandCfg]:
        return manager_group_to_dict(self.commands, ManagerCommandsCfg, CommandCfg, label="command")

    def action_cfgs(self) -> dict[str, ActionCfg]:
        return manager_group_to_dict(self.actions, ManagerActionsCfg, ActionCfg, label="action")

    def event_cfgs(self) -> dict[str, EventCfg]:
        return manager_group_to_dict(self.events, ManagerEventsCfg, EventCfg, label="event")

    def model_query_cfgs(self) -> dict[str, ModelQuery]:
        """Collect task and event model inputs before constructing runtime terms."""
        self.queries.validate()
        queries = dict(self.queries.model)
        for event in self.event_cfgs().values():
            for key, query in event.model_queries().items():
                if key in queries and queries[key] != query:
                    raise ValueError(f"Conflicting model query declarations for {key!r}.")
                queries[key] = query
        return queries

    def observation_group_cfgs(self) -> dict[str, ManagerObservationGroupCfg | dict[str, ObservationTermCfg | None]]:
        if isinstance(self.observations, dict):
            groups = {name: group for name, group in self.observations.items() if group is not None}
        elif isinstance(self.observations, ManagerObservationsCfg):
            groups = self.observations.to_dict()
        else:
            raise TypeError(
                "Manager observation config must be a dict or "
                f"ManagerObservationsCfg, got {type(self.observations).__name__}."
            )

        return groups

    def observation_cfgs(self) -> dict[str, dict[str, ObservationTermCfg]]:
        return {
            name: manager_group_to_dict(
                group,
                ManagerObservationGroupCfg,
                ObservationTermCfg,
                label=f"observation group {name}",
                option_fields=("history_length", "flatten_history_dim", "enable_corruption"),
            )
            for name, group in self.observation_group_cfgs().items()
        }

    def reward_cfgs(self) -> dict[str, RewardTermCfg]:
        return manager_group_to_dict(self.rewards, ManagerRewardsCfg, RewardTermCfg, label="reward")

    def termination_cfgs(self) -> dict[str, TerminationTermCfg]:
        return manager_group_to_dict(
            self.terminations,
            ManagerTerminationsCfg,
            TerminationTermCfg,
            label="termination",
        )


class ManagerEnv(ArrayEnv[EnvCfgType]):
    """Torch-frontend environment whose kernels are built from manager config."""

    def __init__(
        self,
        cfg: EnvCfgType,
        num_envs: int = 1,
        backend: str | None = None,
        seed: int | None = None,
        *,
        headless: bool = False,
        record: RecordConfig | None = None,
    ) -> None:
        """Construct a manager environment using the selected simulator backend.

        The numerical manager kernels run on the generic Torch executor
        (:class:`motrix_env_core.torch_manager.runtime.TorchManagerRuntime`).
        """
        if not isinstance(cfg, ManagerBasedEnvCfg):
            raise TypeError(f"{type(cfg).__name__} must inherit ManagerBasedEnvCfg.")
        super().__init__(cfg, num_envs)
        self._build_seed = 1 if seed is None else seed
        from motrix_env_core.manager.random import RandomSource

        # Root Torch seeding belongs to the training entry point, not env construction.
        self._random = RandomSource()
        from motrix_env_core.sim.registry import create_sim_backend, default_sim_backend_name

        factory = create_sim_backend(backend or cfg.backend or default_sim_backend_name())
        if not factory.capabilities.env_creation:
            raise ValueError(
                f"Backend {factory.name!r} cannot create a DirectEnv or ManagerEnv. "
                f"{factory.capabilities.env_creation_unavailable_reason}"
            )
        # Construction compiles the scene inside the backend: no compiled
        # artifact crosses the boundary.
        render = RenderConfig(headless=headless, record=record)
        self.sim: SimBackend = factory(cfg.scene, cfg.sim, num_envs, render=render)
        self.model = self.sim.compile_model(cfg.model_query_cfgs())
        # Full-width ctrl buffer in canonical actuator order, owned by the
        # compiled ctrl write program; routing happens here, the backend only
        # receives the merged targets.
        # BuildContext availability follows this fixed order (see its docstring):
        # commands -> actions -> events -> rewards -> terminations -> observations.
        # Action factories see all commands but no actions; event and numerical
        # term factories see both complete collections.
        self._initialize_manager_state()
        self._build_managers(cfg)
        self._compile_simulator_reads(cfg)
        from motrix_env_core.manager.resolver import ManagerProgramResolver

        self._manager_context = ManagerProgramResolver(self).resolve_manager_context()
        reset_terms = self._event_manager.reset_terms() if self._event_manager is not None else {}
        self._reset_program = ManagerProgramResolver(self).resolve_reset_program(reset_terms)
        self._reset_manager = ResetManager(reset_terms, self.sim, self._reset_program)
        self._observations_ready = False

    def _initialize_manager_state(self) -> None:
        self.metrics: dict[str, torch.Tensor] = {}
        self._event_manager: EventManager | None = None
        self._prephysics_writes: WriteProgram | None = None
        self._action_buffers: dict[str, torch.Tensor] = {}
        self._step_buffers: dict[str, dict[str, torch.Tensor]] = {}
        self._manager_kernels: ManagerKernels | None = None
        self._kernel_buffers: tuple[Any, ...] | None = None
        self._sim_reset_requested = torch.zeros((self.num_envs, 1), dtype=torch.bool)
        self._compiled_manager_program: ResolvedManagerProgram | None = None

    def _register_metrics(self, declared: dict[str, torch.Tensor]) -> None:
        """Merge one manager's metric declarations into the env namespace.

        Cross-manager duplicate detection happens here, the single owner of
        the namespace, instead of inside each manager's constructor.
        """
        for metric_name, value in declared.items():
            if metric_name in self.metrics:
                raise ValueError(f"Duplicate per-environment metric name: {metric_name!r}")
            self.metrics[metric_name] = value

    def _build_managers(self, cfg: ManagerBasedEnvCfg) -> None:
        self._command_manager = CommandManager(
            cfg.command_cfgs(),
            build_context=self.build_context(actions={}, commands={}),
            num_envs=self.num_envs,
        )
        self._register_metrics(self._command_manager.metrics)
        self._action_manager = ActionManager(
            cfg.action_cfgs(),
            build_context=self.build_context(actions={}, commands=self._command_manager.terms),
            actuators=tuple(self.model.actuators),
        )
        manager_context = self.build_context(actions=self._action_manager.terms, commands=self._command_manager.terms)
        event_cfgs = cfg.event_cfgs()
        self._event_manager = EventManager(event_cfgs, manager_context, self.sim) if event_cfgs else None
        self._compile_prephysics_writes()
        self._reward_manager = RewardManager(cfg.reward_cfgs(), manager_context, self.num_envs)
        self.termination_manager = TerminationManager(cfg.termination_cfgs(), manager_context)
        self._register_metrics(self.termination_manager.metrics)
        self._observation_terms = assemble_observation_terms(cfg, manager_context)

    def _compile_prephysics_writes(self) -> None:
        """Compile action ctrl writes and all step-event writes into one program.

        One full-batch execution per control step crosses the simulator
        boundary once, instead of one crossing per action batch plus one per
        step event. Duplicate ctrl routes (an event writing actuator targets)
        fail at compile time.
        """
        merged: dict[str, SimWrite] = dict(self._action_manager.write_declarations)
        if self._event_manager is not None:
            for event_name, writes in self._event_manager.step_write_declarations().items():
                for key, write in writes.items():
                    if key in merged:
                        raise ValueError(
                            f"Duplicate pre-physics write key {key!r} declared by step event {event_name!r}."
                        )
                    merged[key] = write
        self._prephysics_writes = self.sim.compile_writes(merged, reset=False) if merged else None
        if self._prephysics_writes is None:
            return
        self._action_buffers = {
            name: self._prephysics_writes.buffer(name) for name in self._action_manager.write_declarations
        }
        if self._event_manager is not None:
            self._step_buffers = {
                event_name: {key: self._prephysics_writes.buffer(key) for key in writes}
                for event_name, writes in self._event_manager.step_write_declarations().items()
            }

    def _compile_simulator_reads(self, cfg: ManagerBasedEnvCfg) -> None:
        self._term_query_keys: dict[Any, str] = {}
        declared = dict(cfg.queries.data)
        collected_index = 0
        terms = (
            self._reward_manager.terms.values(),
            self.termination_manager.terms.values(),
            (term for group in self._observation_terms.values() for term in group.values()),
        )
        for term_group in terms:
            for term in term_group:
                for arg in (*term.args, *term.kwargs.values()):
                    if isinstance(arg, SimDataQuery) and arg not in self._term_query_keys:
                        key = f"terms.args[{collected_index}]"
                        collected_index += 1
                        self._term_query_keys[arg] = key
                        existing = declared.get(key)
                        if existing is not None and existing != arg:
                            raise ValueError(f"Unequal declarations under term-arg key {key!r}.")
                        declared[key] = arg
        merged = _merge_query_declarations(declared, (), label="simulator data")
        self.sim_data: ReadProgram = self.sim.compile_reads(merged)

    def build_context(
        self,
        actions: dict[str, Any] | None = None,
        commands: dict[str, CommandTerm] | None = None,
    ) -> BuildContext:
        return BuildContext(
            cfg=self.cfg,
            actions=self._action_manager.terms if actions is None else actions,
            commands=self._command_manager.terms if commands is None else commands,
            model=self.model,
            num_envs=self.num_envs,
            seed=self._build_seed,
        )

    def create_renderer(self, config: RenderConfig) -> SimRenderer:
        return self.sim.create_renderer(
            config,
            num_envs=self.num_envs,
            render_spacing=self.render_spacing,
        )

    @property
    def num_dof_pos(self) -> int:
        return self.sim.num_dof_pos

    @property
    def num_dof_vel(self) -> int:
        return self.sim.num_dof_vel

    @property
    def num_actuators(self) -> int:
        return self.sim.num_actuators

    def physics_step(self) -> None:
        if self._prephysics_writes is not None:
            self._prephysics_writes.execute()
        if self._event_manager is not None:
            with self.perf.scope("interval_events"):
                assert self._compiled_manager_program is not None
                self._event_manager.apply_interval(self._compiled_manager_program.context, self._cfg.ctrl_dt)
        self.sim.step(self._cfg.sim_substeps, result=self.engine_error_codes)

    @property
    def state(self) -> ArrayEnvState:
        """Project the public state over the manager-owned runtime tensors."""
        if not self._observations_ready:
            raise RuntimeError("Manager state is available after initialize() prepares observations.")
        return ArrayEnvState(
            obs=self.observation_manager.observation,
            reward=self._reward_manager.total_reward,
            terminated=self.termination_manager.terminated,
            truncated=self._truncated,
            episode_steps=self._episode_steps,
            reward_terms=self._reward_manager.reward_terms,
            metrics=self._metrics,
            final_obs=self._final_obs,
        )

    def _init_owned_state(self) -> None:
        startup_started = perf_counter()
        env_name = type(self).__name__
        if not self._observations_ready:
            logger.info("Manager env %r startup begin: num_envs=%d", env_name, self.num_envs)
            # Reset hooks may read the simulator arena before overwriting rows.
            self._refresh_sim_reads()
        self._reward_manager.total_reward.zero_()
        self._reward_manager.term_rewards.zero_()
        self._reward_manager.weighted_term_rewards.zero_()
        self.termination_manager.terminated.zero_()
        self.termination_manager._term_masks.zero_()
        self._sim_reset_requested.zero_()
        logger.info("Manager env %r owned state ready in %.3fs", env_name, perf_counter() - startup_started)

    def _finalize_initial_state(self) -> None:
        """Resolve observation storage from the first formally reset inputs."""
        for hook in self._reset_program.command_updates:
            hook.function(self._manager_context.commands[hook.receiver_key], self._manager_context)
        if not self._observations_ready:
            groups = create_observation_groups(
                self.cfg, self._manager_context, self._observation_terms, self._term_query_keys
            )
            self.observation_manager = ObservationManager(groups, self.num_envs)
            self._manager_kernels = self._build_manager_kernels()
            self.observation_manager.bind_observe_kernel(self._manager_kernels.observe_kernel)
            self._kernel_buffers = self._make_kernel_buffers()
            self._metrics = self._make_metrics_view()
            self._observations_ready = True

    def _prev_physics_step(self) -> None:
        self._sim_reset_requested.fill_(False)
        super()._prev_physics_step()

    def _execute_evaluate_kernel(self) -> None:
        """Evaluate rewards and terminations against the current command."""
        assert self._manager_kernels is not None
        assert self._kernel_buffers is not None
        self._manager_kernels.evaluate_kernel(
            self._manager_kernels.reward_weights,
            self._kernel_buffers,
            EvaluationOutputs(reward=self._reward_manager.total_reward, terminated=self.termination_manager.terminated),
        )

    def _capture_final_obs(self, env_ids: torch.Tensor) -> FinalObs:
        return self.observation_manager.preview(env_ids)

    @property
    def action_cfgs(self) -> dict[str, ActionCfg]:
        return self._action_manager.cfgs

    @property
    def action_terms(self):
        return self._action_manager.terms

    @property
    def sim_reset_terms(self) -> dict[str, ResetTerm]:
        return self._reset_manager.terms

    @property
    def sim_reset_writes(self) -> dict[str, dict[str, SimWrite]]:
        return self._reset_manager.writes

    @property
    def action_slices(self) -> dict[str, slice]:
        return self._action_manager.slices

    @property
    def action_actuators(self) -> dict[str, tuple[Any, ...] | None]:
        return self._action_manager.actuators

    @property
    def observation_spec(self) -> ObservationSpec:
        if not self._observations_ready:
            raise RuntimeError("Manager observation_spec is available after initialize().")
        return self.observation_manager.spec

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_manager.space

    def _pre_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        """Transition phase hook: the step is starting.

        ``state.obs`` is the published starting observation ``s_t`` and stays
        unchanged through all three phase hooks. Other state fields are live
        transition outputs, already cleared for this step, not a snapshot of
        the previous result. The action has not been applied yet, so action-state
        views still expose the previous transition's raw actions.
        """

    def _post_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        """Transition phase hook: action and step-event outputs are ready.

        Action terms have processed the action and step events have filled
        their buffers. The merged write program has not executed yet; it runs
        at the start of physics_step. ``current()``/``previous()`` expose this
        step's raw action and its predecessor. Physics has not stepped yet;
        ``state.obs`` still contains the published starting observation.
        """

    def _post_physics(self, state: ArrayEnvState) -> None:
        """Transition phase hook: physics has advanced.

        Simulator views contain the advanced physical state; reward and
        termination have not been evaluated yet. ``state.obs`` still contains
        the starting observation, not the endpoint: observation publication
        happens later, after evaluation and any automatic reset.
        """

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        self._pre_action(actions, state)
        expected_shape = (self.num_envs, self.action_space.shape[0])
        if actions.shape != expected_shape:
            raise ValueError(f"Expected action shape {expected_shape}, got {tuple(actions.shape)}.")
        if self._manager_kernels is None:
            # Pre-initialize callers exercise action-term processing only;
            # step events need the resolved context and fire from the kernel.
            self._action_manager.process(actions, self._action_buffers)
        else:
            self._manager_kernels.prephysics_kernel(actions)
        self._post_action(actions, state)

    def _reset_sim_rows(self, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        """Run the simulator-only stages of the reset pipeline for selected rows.

        Clears frontend ctrl targets to mirror the backend's reset-row ctrl
        clearing, reruns the reset kernel (command ``reset`` hooks followed
        by the configured sim reset terms), and rereads kernel inputs.
        """
        # The backend clears its own ctrl channels on reset; mirror that for the
        # frontend buffer so unrouted actuators do not see stale targets.
        with self.perf.scope("clear_ctrl_targets"):
            for buffer in self._action_buffers.values():
                buffer[env_ids] = 0.0
        with self.perf.scope("apply_sim_reset"):
            self._reset_manager.reset(env_ids, episode_reset)
        with self.perf.scope("reset_read_inputs"):
            self.sim_data.execute(env_ids)

    def _reset_done_envs(self) -> None:
        """Reset done lanes and requested sim-reset lanes in one pass.

        Sim-reset requests (command terms setting ``ctx.sim_reset_requested``
        mid-transition) join the episode resets in a single reset-kernel run.
        They are not episode boundaries: lanes that also finished their episode
        take the full reset path only, and episode bookkeeping stays untouched
        for sim-reset-only lanes.
        """
        with self.perf.scope("done_mask"):
            done = self.state.terminated | self._truncated
            sim_reset_mask = self._sim_reset_requested[:, 0]
            sim_reset_ids = torch.nonzero(sim_reset_mask & ~done, as_tuple=False).flatten()
            env_ids = torch.nonzero(done, as_tuple=False).flatten()
        if not env_ids.numel() and not sim_reset_ids.numel():
            return
        if env_ids.numel():
            self._clear_engine_error_rewards()
            with self.perf.scope("select_done"):
                self._episode_steps[env_ids] = 0
        with self.perf.scope("reset_envs"):
            self._reset_rows(
                env_ids,
                None if not sim_reset_ids.numel() else sim_reset_ids,
            )

    def reset(self, env_ids: torch.Tensor, sim_reset_ids: torch.Tensor | None = None) -> None:
        """Reset episode lanes fully and sim-reset the rest in one pass.

        ``env_ids`` and ``sim_reset_ids`` are integer torch tensors (the
        manager frontend's public currency).

        Episode lanes (``env_ids``) run the host lifecycle resets (action
        resets); sim-reset lanes (``ctx.sim_reset_requested`` set
        mid-transition) skip them — with no lane terminating, they would not
        change any state. Both sets join one reset-kernel run: command
        ``reset`` hooks (with ``episode_reset`` marking episode lanes)
        resample lane state, the configured sim reset terms rewrite simulator
        rows, and kernel inputs are reread once for the union. Simulator-only
        resets do not publish a new observation at the same control time;
        ordinary compute calls retain the published window until the next step
        appends its endpoint. Episode-reset lanes instead publish a first frame
        on the next compute call.
        """
        env_ids = _validate_reset_ids(env_ids, "env_ids")
        if sim_reset_ids is not None:
            sim_reset_ids = _validate_reset_ids(sim_reset_ids, "sim_reset_ids")
        self._final_obs = None
        self._reset_rows(env_ids, sim_reset_ids)
        self._episode_steps[env_ids] = 0

    def _reset_rows(self, env_ids: torch.Tensor, sim_reset_ids: torch.Tensor | None = None) -> None:
        """Torch-control-plane reset shared by the public wrapper and the
        internal auto-reset flow."""
        if env_ids.numel():
            if self._event_manager is not None:
                self._event_manager.reset(env_ids)
            # The first formal reset precedes observation allocation. New
            # storage starts with every history marked for repeat-fill.
            if self._observations_ready:
                self.observation_manager.reset(env_ids)
            with self.perf.scope("action_reset"):
                self._action_manager.reset(env_ids)
        # Bool (K,) flags align with the merged env_ids: True for full episode
        # resets (also initialization/explicit restarts), False for sim-only
        # resets that continue the episode. They do not encode termination.
        # Context remains whole-batch and never carries reset-pass scratch.
        episode_reset = torch.ones_like(env_ids, dtype=torch.bool)
        if sim_reset_ids is not None and sim_reset_ids.numel():
            if env_ids.numel():
                # Episode reset wins when the public caller supplies overlapping sets.
                sim_reset_ids = sim_reset_ids[~torch.isin(sim_reset_ids, env_ids)]
            episode_reset = torch.cat([episode_reset, torch.zeros_like(sim_reset_ids, dtype=torch.bool)])
            env_ids = torch.cat([env_ids, sim_reset_ids])
        if env_ids.numel():
            self._reset_sim_rows(env_ids, episode_reset)

    def _make_metrics_view(self) -> dict[str, Any]:
        """Assemble the persistent live metrics view for the current state.

        Values are views into the kernel reward/termination buffers and the
        term-owned CPU tensor arrays, so kernels write them in place every
        step and nothing needs rebuilding per transition. Host-side writers
        may add batch-level scalar entries (e.g. sampler statistics at reset
        time). Consumers retain values across steps through
        ``ArrayEnvState.process_metrics()``.
        """
        assert self._compiled_manager_program is not None
        assert self._kernel_buffers is not None
        termination_masks = self._kernel_buffers[2]
        metrics = {
            term.name: termination_masks[:, term.index] for term in self._compiled_manager_program.layout.terminations
        }
        # Single-column term metrics export as ``(N,)`` per-env vectors.
        metrics.update(
            {
                name: (value[:, 0] if value.ndim == 2 and value.shape[1] == 1 else value)
                for name, value in self.metrics.items()
            }
        )
        return metrics

    def compute_transition(self, state: ArrayEnvState) -> None:
        with self.perf.scope("read_inputs"):
            self._refresh_sim_reads()
        with self.perf.scope("evaluate"):
            self._post_physics(state)
            self._execute_evaluate_kernel()

    def _pre_compute_observation(self) -> None:
        self.observation_manager.begin_step()

    def compute_observation(self, state: ArrayEnvState) -> None:
        """Publish a whole-batch frame into the selected slot and append history.

        Initialization and extra explicit publications keep the current slot.
        After a step endpoint, read the new projection via ``self.state``.
        """
        with self.perf.scope("observe"):
            self.observation_manager.commit()

    def reset_observation(self, state: ArrayEnvState, env_ids: torch.Tensor) -> None:
        """Repeat-fill explicit episode-reset rows without advancing other lanes."""
        with self.perf.scope("observe"):
            self.observation_manager.publish_reset(env_ids)

    @property
    def command_cfgs(self) -> dict[str, CommandCfg]:
        return self._command_manager.cfgs

    @property
    def command_terms(self) -> dict[str, CommandTerm]:
        return self._command_manager.terms

    @property
    def manager_layout(self) -> ManagerLayout:
        if self._compiled_manager_program is None:
            raise RuntimeError("Manager layout is available after initialize() builds the manager kernels.")
        return self._compiled_manager_program.layout

    def _build_manager_kernels(self) -> ManagerKernels:
        from motrix_env_core.manager.resolver import ManagerProgramResolver
        from motrix_env_core.torch_manager.runtime import TorchManagerRuntime

        self._compiled_manager_program = ManagerProgramResolver(self).build(
            self.observation_manager.groups, self.observation_manager.spec
        )
        self._torch_runtime = TorchManagerRuntime(self, self._compiled_manager_program)
        return self._torch_runtime.kernels()

    @property
    def observation_groups(self) -> dict[str, ObservationGroupEntry]:
        """Return the initialized environment-local runtime observation groups."""
        if not self._observations_ready:
            raise RuntimeError("Manager observation groups are available after initialize().")
        return self.observation_manager.groups

    def _make_kernel_buffers(self) -> tuple[torch.Tensor, ...]:
        # Per-term buffers were allocated by the managers in declaration
        # order at construction; the resolver's layout indices follow the
        # same order.
        buffers = (
            self._reward_manager.term_rewards,
            self._reward_manager.weighted_term_rewards,
            self.termination_manager._term_masks,
        )
        self._kernel_buffers = buffers
        return buffers

    def _refresh_sim_reads(self, env_ids: torch.Tensor | None = None) -> None:
        """Refresh the simulator-backed kernel inputs in place.

        One native batch read rewrites the simulator-owned arena; ``env_ids``
        refreshes only the selected rows (post-reset rereads).
        """
        with self.perf.scope("sim_read"):
            self.sim_data.execute(env_ids)
