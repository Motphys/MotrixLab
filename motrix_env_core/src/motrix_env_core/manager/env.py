# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import field
from time import perf_counter
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import gymnasium as gym
import torch

from motrix_env_core.array.env import ArrayEnv, ArrayEnvState, EnvCfgType, FinalObs
from motrix_env_core.base import EnvCfg
from motrix_env_core.config import configclass
from motrix_env_core.config.manager import manager_group_to_dict
from motrix_env_core.manager.actions import (
    ActionCfg,
    ActionManager,
    ActionTerm,
    ManagerActionsCfg,
    collect_action_simbindings,
)
from motrix_env_core.manager.commands import CommandCfg, CommandManager, CommandTerm, ManagerCommandsCfg
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.manager.control import ActuatorControlManager
from motrix_env_core.manager.events import EventCfg, EventManager, ManagerEventsCfg
from motrix_env_core.manager.kernel import EvaluationOutputs
from motrix_env_core.manager.metrics import MetricsManager, MetricTermCfg
from motrix_env_core.manager.observations import (
    ManagerObservationGroupCfg,
    ManagerObservationsCfg,
    ObservationGroupEntry,
    ObservationManager,
    ObservationTermCfg,
    assemble_observation_terms,
    create_observation_groups,
)
from motrix_env_core.manager.parameter_tree import iter_parameter_leaves
from motrix_env_core.manager.reset import ResetManager
from motrix_env_core.manager.rewards import ManagerRewardsCfg, RewardManager, RewardTermCfg
from motrix_env_core.manager.shared import SharedDataCfg, build_shared_data
from motrix_env_core.manager.terminations import (
    ManagerTerminationsCfg,
    TerminationManager,
    TerminationTermCfg,
)
from motrix_env_core.manager.terms import materialize_parameter, validate_model_declaration_value
from motrix_env_core.observations import ObservationSpec
from motrix_env_core.sim import (
    ModelQuery,
    ReadProgram,
    SimDataQuery,
)
from motrix_env_core.sim.backend import RecordConfig, RenderConfig, SimBackend, SimRenderer
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.write import SimWrite, WriteProgram

if TYPE_CHECKING:
    from motrix_env_core.manager.executor import ManagerKernels
    from motrix_env_core.manager.resolver import ManagerLayout, ResolvedManagerProgram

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


@configclass
class ManagerBasedEnvCfg(EnvCfg):
    """Python environment config with manager groups at the top level.

    Manager declarations may contain functions, queries and model inputs. Their
    conversion or composition through OmegaConf is not a supported contract;
    Hydra-driven training settings belong to the separate RL task configuration.

    To enforce ``max_episode_seconds``, include ``FuncTerminationCfg(func=time_out,
    time_out=True)`` in ``terminations``. Manager environments have no implicit timeout.
    """

    commands: dict[str, CommandCfg | None] = field(default_factory=dict)
    events: dict[str, EventCfg | None] = field(default_factory=dict)
    actions: dict[str, ActionCfg | None] = field(default_factory=dict)
    observations: (
        ManagerObservationsCfg | dict[str, ManagerObservationGroupCfg | dict[str, ObservationTermCfg | None] | None]
    ) = field(default_factory=dict)
    rewards: dict[str, RewardTermCfg | None] = field(default_factory=dict)
    metrics: dict[str, MetricTermCfg | None] = field(default_factory=dict)
    terminations: dict[str, TerminationTermCfg | None] = field(default_factory=dict)

    shared: dict[str, SharedDataCfg | None] = field(default_factory=dict, kw_only=True)

    def shared_cfgs(self) -> dict[str, SharedDataCfg]:
        return manager_group_to_dict(self.shared, None, SharedDataCfg, label="shared")

    def command_cfgs(self) -> dict[str, CommandCfg]:
        return manager_group_to_dict(self.commands, ManagerCommandsCfg, CommandCfg, label="command")

    def action_cfgs(self) -> dict[str, ActionCfg]:
        return manager_group_to_dict(self.actions, ManagerActionsCfg, ActionCfg, label="action")

    def event_cfgs(self) -> dict[str, EventCfg]:
        return manager_group_to_dict(self.events, ManagerEventsCfg, EventCfg, label="event")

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
            name: (
                group.to_dict()
                if isinstance(group, ManagerObservationGroupCfg)
                else manager_group_to_dict(
                    group, ManagerObservationGroupCfg, ObservationTermCfg, label=f"observation group {name}"
                )
            )
            for name, group in self.observation_group_cfgs().items()
        }

    def reward_cfgs(self) -> dict[str, RewardTermCfg]:
        return manager_group_to_dict(self.rewards, ManagerRewardsCfg, RewardTermCfg, label="reward")

    def metric_cfgs(self) -> dict[str, MetricTermCfg]:
        return manager_group_to_dict(self.metrics, None, MetricTermCfg, label="metric")

    def termination_cfgs(self) -> dict[str, TerminationTermCfg]:
        return manager_group_to_dict(
            self.terminations,
            ManagerTerminationsCfg,
            TerminationTermCfg,
            label="termination",
        )


def _collect_model_queries(
    cfg: ManagerBasedEnvCfg,
    action_simbindings: Mapping[str, Mapping[str, SimModelDeclaration | SimDataQuery | SimWrite]],
) -> tuple[ModelQuery, ...]:
    """Merge host declarations using the same action snapshot as final binding."""
    from motrix_env_core.manager.events import FuncEventCfg
    from motrix_env_core.manager.functional import bind_functional_params
    from motrix_env_core.manager.metrics import FuncMetricCfg
    from motrix_env_core.manager.observations import FuncObservationCfg
    from motrix_env_core.manager.rewards import FuncRewardCfg
    from motrix_env_core.manager.terminations import FuncTerminationCfg

    required: dict[ModelQuery, None] = {}
    for declarations in action_simbindings.values():
        for value in declarations.values():
            if isinstance(value, ModelQuery) and value not in required:
                required[value] = None
    groups = (
        cfg.event_cfgs(),
        cfg.reward_cfgs(),
        cfg.metric_cfgs(),
        cfg.termination_cfgs(),
        *cfg.observation_cfgs().values(),
    )
    for group in groups:
        for term_cfg in group.values():
            if not isinstance(
                term_cfg, (FuncEventCfg, FuncObservationCfg, FuncRewardCfg, FuncMetricCfg, FuncTerminationCfg)
            ):
                continue
            params = bind_functional_params(
                term_cfg.func, term_cfg.params, runtime_parameters=2 if isinstance(term_cfg, FuncEventCfg) else 1
            )
            for _, value in iter_parameter_leaves(params, path="params"):
                if isinstance(value, ModelQuery) and value not in required:
                    required[value] = None
    return tuple(required)


class ManagerEnv(ArrayEnv[EnvCfgType]):
    """Torch-frontend environment whose kernels are built from manager config."""

    # -- Construction and dependency binding ----------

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
        (:class:`motrix_env_core.manager.executor.TorchManagerExecutor`).
        """
        if not isinstance(cfg, ManagerBasedEnvCfg):
            raise TypeError(f"{type(cfg).__name__} must inherit ManagerBasedEnvCfg.")
        super().__init__(cfg, num_envs)
        self._build_seed = 1 if seed is None else seed
        from motrix_env_core.manager.random import RandomSource

        # Root Torch seeding belongs to the training entry point, not env construction.
        self._random = RandomSource()
        from motrix_env_core.sim.registry import resolve_env_backend

        factory = resolve_env_backend(backend if backend is not None else cfg.backend)
        # Construction compiles the scene inside the backend: no compiled
        # artifact crosses the boundary.
        render = RenderConfig(headless=headless, record=record)
        self.sim: SimBackend = factory(cfg.scene, cfg.sim, num_envs, render=render)
        self._action_simbindings = {
            name: collect_action_simbindings(action_cfg, context=f"action.{name}")
            for name, action_cfg in cfg.action_cfgs().items()
        }
        self._model = self.sim.compile_model(_collect_model_queries(cfg, self._action_simbindings))
        # Full-width ctrl buffer in canonical actuator order, owned by the
        # compiled ctrl write program; routing happens here, the backend only
        # receives the merged targets.
        # BuildContext availability follows this fixed order (see its docstring):
        # shared data -> commands -> actions -> events -> rewards -> metrics -> terminations -> observations.
        # Action declarations were captured before model compilation; runtimes are constructed below.
        # Event and numerical factories see the complete action and command collections.
        self._actuator_controls = ActuatorControlManager(self.sim, cfg.scene, self.num_envs)
        self._allocate_manager_state()
        self._build_managers(cfg)
        self._compile_simulator_reads()
        self._bind_action_sim()
        self._bind_command_sim()
        from motrix_env_core.manager.resolver import ManagerProgramResolver

        self._manager_context = ManagerContext(
            env_id=torch.arange(self.num_envs, dtype=torch.int64),
            shared=self._shared,
            actions=dict(self._action_manager.terms),
            commands=dict(self._command_manager.terms),
            metrics=dict(self._metrics_manager.metrics),
            dt=float(self.cfg.ctrl_dt),
            rand=self._random,
            sim_reset_requested=self._sim_reset_requested,
            terminated=self._termination_manager.terminated,
            truncated=self._truncated,
            episode_steps=self._episode_steps,
            common_steps=self.common_steps,
            max_episode_steps=self.cfg.max_episode_steps or 0,
            sim_failed=self.engine_error_mask,
            reward=self._reward_manager.total_reward,
        )
        self._program_resolver = ManagerProgramResolver(
            read_views={key: self._sim_reads.view(key) for key in self._sim_reads.keys},
            term_query_keys=self._term_query_keys,
            model_values=self._resolved_sim_model_params,
        )
        if self._event_manager is not None:
            self._event_manager.bind_calls(self._term_query_keys, self._resolved_sim_model_params, sim=self.sim)
        sim_reset_terms = self._event_manager.sim_reset_terms() if self._event_manager is not None else {}
        self._reset_program = self._program_resolver.resolve_reset_program(
            context=self._manager_context,
            episode_reset_calls=tuple(self._event_manager.episode_reset_calls)
            if self._event_manager is not None
            else (),
            sim_reset_terms=sim_reset_terms,
        )
        self._reset_manager = ResetManager(
            sim_reset_terms,
            self.sim,
            self._reset_program,
            reset_metrics=self._metrics_manager.reset,
            controls=self._actuator_controls,
        )
        self._observations_ready = False

    def _allocate_manager_state(self) -> None:
        self._resolved_sim_model_params: dict[SimModelDeclaration, Any] = {}
        self._metrics_manager = MetricsManager(self.num_envs)
        self._event_manager: EventManager | None = None
        self._prephysics_writes: WriteProgram | None = None
        self._action_buffers: dict[str, torch.Tensor] = {}
        self._manager_kernels: ManagerKernels | None = None
        self._kernel_buffers: tuple[Any, ...] | None = None
        self._sim_reset_requested = torch.zeros((self.num_envs, 1), dtype=torch.bool)
        self._compiled_manager_program: ResolvedManagerProgram | None = None

    def _build_managers(self, cfg: ManagerBasedEnvCfg) -> None:
        self._shared = build_shared_data(
            cfg.shared_cfgs(),
            BuildContext(cfg=cfg, actions={}, commands={}, num_envs=self.num_envs, seed=self._build_seed),
        )
        self._command_manager = CommandManager(
            cfg.command_cfgs(),
            build_context=self._build_context(actions={}, commands={}),
            num_envs=self.num_envs,
        )
        self._metrics_manager.register(self._command_manager.metrics)
        sim_model_params: dict[str, dict[str, Any]] = {}
        for name, declarations in self._action_simbindings.items():
            sim_model_params[name] = {}
            for key, declaration in declarations.items():
                if isinstance(declaration, SimModelDeclaration):
                    self._bind_model_declaration(declaration, context=f"action.{name}.{key}")
                    sim_model_params[name][key] = self._resolved_sim_model_params[declaration]
        self._action_manager = ActionManager(
            cfg.action_cfgs(),
            build_context=self._build_context(actions={}, commands=self._command_manager.terms),
            entity_map=self.sim.entity_map,
            sim_model_params=sim_model_params,
        )
        manager_context = self._build_context(actions=self._action_manager.terms, commands=self._command_manager.terms)
        event_cfgs = cfg.event_cfgs()
        self._event_manager = EventManager(event_cfgs, manager_context) if event_cfgs else None
        self._compile_prephysics_writes()
        self._reward_manager = RewardManager(cfg.reward_cfgs(), manager_context, self.num_envs)
        self._metrics_manager.build_terms(cfg.metric_cfgs(), manager_context)
        self._termination_manager = TerminationManager(cfg.termination_cfgs(), manager_context)
        self._metrics_manager.reserve(self._termination_manager.terms)
        self._metrics_manager.register(self._termination_manager.metrics)
        self._observation_terms = assemble_observation_terms(cfg, manager_context)

    def _compile_prephysics_writes(self) -> None:
        """Compile action ctrl writes and all step-event writes into one program.

        Immediate writes share one native submission. With control delay,
        state writes and applied controls are fused at the final control tick.
        Interval events have already executed before action/step computation.
        Duplicate ctrl routes fail at compile time.
        """
        action_writes = {
            f"actions[{name!r}].{key}": declaration
            for name, declarations in self._action_simbindings.items()
            for key, declaration in declarations.items()
            if isinstance(declaration, SimWrite)
        }
        merged: dict[str, SimWrite] = dict(action_writes)
        event_keys: dict[str, dict[str, str]] = {}
        if self._event_manager is not None:
            for event_name, writes in self._event_manager.step_write_declarations().items():
                event_keys[event_name] = {}
                for key, write in writes.items():
                    compiled_key = f"events[{event_name!r}].{key}"
                    if compiled_key in merged:
                        raise ValueError(
                            f"Duplicate pre-physics write key {key!r} declared by step event {event_name!r}."
                        )
                    merged[compiled_key] = write
                    event_keys[event_name][key] = compiled_key
        self._prephysics_writes = self._actuator_controls.bind_prephysics_writes(merged) if merged else None
        if self._prephysics_writes is None:
            return
        self._action_buffers = {name: self._prephysics_writes.buffer(name) for name in action_writes}
        if self._event_manager is not None:
            self._event_manager.bind_step_buffers(
                {
                    event_name: {
                        key: self._prephysics_writes.buffer(compiled_key) for key, compiled_key in keys.items()
                    }
                    for event_name, keys in event_keys.items()
                }
            )

    def _additional_simulator_inputs(self) -> tuple[SimDataQuery, ...]:
        """Declare subclass-owned reads; the framework assigns diagnostic keys."""
        return ()

    def _bind_model_declaration(self, declaration: SimModelDeclaration, *, context: str) -> None:
        """Resolve each numerical declaration once into the environment-owned binding table."""
        if declaration not in self._resolved_sim_model_params:
            value = validate_model_declaration_value(declaration.resolve(self._model, context=context), context=context)
            self._resolved_sim_model_params[declaration] = materialize_parameter(value, self.device)

    def _compile_simulator_reads(self) -> None:
        self._term_query_keys: dict[SimDataQuery, str] = {}
        declared: dict[str, SimDataQuery] = {}
        terms = (
            ((f"reward.{name}", term) for name, term in self._reward_manager.terms.items()),
            ((f"metric.{name}", term) for name, term in self._metrics_manager.terms.items()),
            ((f"termination.{name}", term) for name, term in self._termination_manager.terms.items()),
            (
                (f"observation.{group_name}.{name}", term)
                for group_name, group in self._observation_terms.items()
                for name, term in group.items()
            ),
        )
        term_inputs = ((path, term.args, term.kwargs) for group in terms for path, term in group)
        command_inputs = (
            (f"command.{name}", (), declarations) for name, declarations in self._command_manager.simbindings.items()
        )
        event_inputs = (
            ()
            if self._event_manager is None
            else ((f"event.{name}", term.args, term.kwargs) for name, term in self._event_manager.terms.items())
        )
        action_inputs = (
            (f"action.{name}", (), declarations) for name, declarations in self._action_simbindings.items()
        )
        for input_group in (term_inputs, command_inputs, event_inputs, action_inputs):
            for path, args, kwargs in input_group:
                arguments = tuple((f"args[{index}]", arg) for index, arg in enumerate(args)) + tuple(
                    (f"params.{name}", arg) for name, arg in kwargs.items()
                )
                leaves = (
                    leaf for argument_path, arg in arguments for leaf in iter_parameter_leaves(arg, path=argument_path)
                )
                for argument_path, arg in leaves:
                    if isinstance(arg, SimModelDeclaration):
                        self._bind_model_declaration(arg, context=f"{path}.{argument_path}")
                        continue
                    if not isinstance(arg, SimDataQuery):
                        continue
                    if arg not in self._term_query_keys:
                        key = f"{path}.{argument_path}"
                        self._term_query_keys[arg] = key
                        declared[key] = arg
        for index, query in enumerate(self._additional_simulator_inputs()):
            if query not in self._term_query_keys:
                key = f"additional[{index}]"
                self._term_query_keys[query] = key
                declared[key] = query
        self._sim_reads: ReadProgram = self.sim.compile_reads(declared)

    def _bind_action_sim(self) -> None:
        """Complete the action mappings with stable read/write program views."""
        for name, declarations in self._action_simbindings.items():
            term = self._action_manager.terms[name]
            for key, declaration in declarations.items():
                if isinstance(declaration, SimDataQuery):
                    term.sim[key] = self._sim_reads.view(self._term_query_keys[declaration])
                elif isinstance(declaration, SimWrite):
                    term.sim[key] = self._action_buffers[f"actions[{name!r}].{key}"]

    def _bind_command_sim(self) -> None:
        """Fill canonical frozen command runtimes with stable whole-batch read views."""
        for name, declarations in self._command_manager.simbindings.items():
            term = self._command_manager.terms[name]
            term.sim.update(
                {key: self._sim_reads.view(self._term_query_keys[query]) for key, query in declarations.items()}
            )

    def _build_context(
        self,
        actions: dict[str, Any] | None = None,
        commands: dict[str, CommandTerm] | None = None,
    ) -> BuildContext:
        return BuildContext(
            cfg=self.cfg,
            shared=self._shared,
            actions=self._action_manager.terms if actions is None else actions,
            commands=self._command_manager.terms if commands is None else commands,
            model=self._model,
            num_envs=self.num_envs,
            seed=self._build_seed,
        )

    # -- Public state and metadata ----------

    @property
    def state(self) -> ArrayEnvState:
        """Project the public state over the manager-owned runtime tensors."""
        if not self._observations_ready:
            raise RuntimeError("Manager state is available after initialize() prepares observations.")
        return ArrayEnvState(
            obs=self._observation_manager.observation,
            reward=self._reward_manager.total_reward,
            terminated=self._termination_manager.terminated,
            truncated=self._truncated,
            episode_steps=self._episode_steps,
            reward_terms=self._reward_manager.reward_terms,
            metrics=self._metrics,
            episode_metrics=MappingProxyType(self._metrics_manager.episode_metrics),
            final_obs=self._final_obs,
        )

    def _begin_step_metrics(self) -> None:
        self._metrics_manager.begin_step()

    @property
    def action_space(self) -> gym.spaces.Box:
        return self._action_manager.space

    @property
    def observation_spec(self) -> ObservationSpec:
        if not self._observations_ready:
            raise RuntimeError("Manager observation_spec is available after initialize().")
        return self._observation_manager.spec

    @property
    def action_terms(self) -> Mapping[str, ActionTerm]:
        """Borrow action runtimes without exposing structural mutation."""
        return MappingProxyType(self._action_manager.terms)

    @property
    def command_terms(self) -> Mapping[str, CommandTerm]:
        """Borrow command runtimes without exposing structural mutation."""
        return MappingProxyType(self._command_manager.terms)

    @property
    def manager_layout(self) -> ManagerLayout:
        if self._compiled_manager_program is None:
            raise RuntimeError("Manager layout is available after initialize() builds the manager kernels.")
        return self._compiled_manager_program.layout

    @property
    def observation_groups(self) -> Mapping[str, ObservationGroupEntry]:
        """Return the initialized environment-local runtime observation groups."""
        if not self._observations_ready:
            raise RuntimeError("Manager observation groups are available after initialize().")
        return MappingProxyType(self._observation_manager.groups)

    @property
    def num_dof_pos(self) -> int:
        return self.sim.num_dof_pos

    @property
    def num_dof_vel(self) -> int:
        return self.sim.num_dof_vel

    @property
    def num_actuators(self) -> int:
        return self.sim.num_actuators

    def create_renderer(self, config: RenderConfig) -> SimRenderer:
        return self.sim.create_renderer(
            config,
            num_envs=self.num_envs,
            render_spacing=self.render_spacing,
        )

    # -- Initialization ----------

    def _init_owned_state(self) -> None:
        startup_started = perf_counter()
        env_name = type(self).__name__
        if not self._observations_ready:
            logger.info("Manager env %r startup begin: num_envs=%d", env_name, self.num_envs)
            # Startup events and initial reset hooks need a valid simulator snapshot.
            self._refresh_sim_reads()
            if self._event_manager is not None and self._event_manager.apply_startup(
                self._manager_context, sim_states=self._reset_program.sim_states
            ):
                # Refresh once after all startup writes so reset hooks see the updated values.
                self._refresh_sim_reads()
        self._reward_manager.total_reward.zero_()
        self._reward_manager.term_rewards.zero_()
        self._reward_manager.weighted_term_rewards.zero_()
        self._termination_manager.terminated.zero_()
        self._termination_manager.term_masks.zero_()
        self._sim_reset_requested.zero_()
        logger.info("Manager env %r owned state ready in %.3fs", env_name, perf_counter() - startup_started)

    def _finalize_initial_state(self) -> None:
        """Resolve observation storage from the first formally reset inputs."""
        for hook in self._reset_program.command_updates:
            hook.invoke(self._manager_context)
        if not self._observations_ready:
            self._build_observation_runtime()

    def _build_observation_runtime(self) -> None:
        """Infer observation storage after reset and build execution once."""
        from motrix_env_core.manager.resolver import resolve_observation_calls

        calls = resolve_observation_calls(
            self._observation_terms, self._term_query_keys, self._resolved_sim_model_params
        )
        groups = create_observation_groups(
            self.cfg,
            self._manager_context,
            calls,
            sim_states=self._reset_program.sim_states,
        )
        self._observation_manager = ObservationManager(groups, self.num_envs)
        self._manager_kernels = self._build_manager_kernels()
        self._observation_manager.bind_observe_kernel(
            self._manager_kernels.observe_kernel,
            publish_kernel=self._manager_kernels.publish_observation_kernel,
        )
        self._kernel_buffers = self._make_kernel_buffers()
        self._metrics = self._make_metrics_view()
        self._observations_ready = True

    # -- Control-step phases ----------

    def _prev_physics_step(self) -> None:
        self._sim_reset_requested.fill_(False)
        super()._prev_physics_step()

    def _pre_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        """Transition phase hook: the step is starting.

        ``state.obs`` is the published starting observation ``s_t`` and stays
        unchanged through all three phase hooks. Other state fields are live
        transition outputs, already cleared for this step, not a snapshot of
        the previous result. The action has not been applied yet, so action-state
        views still expose the previous transition's raw actions.
        """

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        self._pre_action(actions, state)
        expected_shape = (self.num_envs, self.action_space.shape[0])
        if actions.shape != expected_shape:
            raise ValueError(f"Expected action shape {expected_shape}, got {tuple(actions.shape)}.")
        if self._manager_kernels is None:
            # Pre-initialize callers exercise action-term processing only;
            # step events need the resolved context and fire from the kernel.
            self._action_manager.process_actions(actions)
        else:
            if self._event_manager is not None:
                with self.perf.scope("interval_events"):
                    assert self._compiled_manager_program is not None
                    self._event_manager.apply_interval(
                        self._compiled_manager_program.context,
                        self._cfg.ctrl_dt,
                        sim_states=self._compiled_manager_program.sim_states,
                    )
            self._manager_kernels.prephysics_kernel(actions)
        self._post_action(actions, state)

    def _post_action(self, actions: torch.Tensor, state: ArrayEnvState) -> None:
        """Transition phase hook: action and step-event outputs are ready.

        Action terms have processed the action and step events have filled
        their buffers. The merged write program has not executed yet; it runs
        at the start of physics_step. ``current()``/``previous()`` expose this
        step's raw action and its predecessor. Physics has not stepped yet;
        ``state.obs`` still contains the published starting observation.
        """

    def physics_step(self) -> None:
        """Submit held controls once and retain native batched physics stepping.

        Action process callbacks run once per policy step in prephysics,
        not inside the backend's physics-substep loop.
        """
        if self._prephysics_writes is not None:
            self._prephysics_writes.execute()
        if self._cfg.sim_substeps > 0:
            self._actuator_controls.advance()
        self.sim.step(self._cfg.sim_substeps, result=self.engine_error_codes)

    def _post_physics(self, state: ArrayEnvState) -> None:
        """Transition phase hook: physics has advanced.

        Simulator views contain the advanced physical state; reward and
        termination have not been evaluated yet. ``state.obs`` still contains
        the starting observation, not the endpoint: observation publication
        happens later, after evaluation and any automatic reset.
        """

    def compute_transition(self, state: ArrayEnvState) -> None:
        with self.perf.scope("read_inputs"):
            self._refresh_sim_reads()
        with self.perf.scope("evaluate"):
            self._post_physics(state)
            self._execute_evaluate_kernel()

    @property
    def has_truncation(self) -> bool:
        """A configured timeout term can truncate independently of the episode limit."""
        return any(term.time_out for term in self._termination_manager.terms.values())

    def _execute_evaluate_kernel(self) -> None:
        """Evaluate rewards and terminations against the current command."""
        assert self._manager_kernels is not None
        assert self._kernel_buffers is not None
        self._manager_kernels.evaluate_kernel(
            self._manager_kernels.reward_weights,
            self._kernel_buffers,
            EvaluationOutputs(
                reward=self._reward_manager.total_reward,
                terminated=self._termination_manager.terminated,
                truncated=self._truncated,
            ),
        )

    def _pre_compute_observation(self) -> None:
        self._observation_manager.begin_step()

    def compute_observation(self, state: ArrayEnvState) -> None:
        """Publish a whole-batch frame into the selected slot and append history.

        Initialization and extra explicit publications keep the current slot.
        After a step endpoint, read the new projection via ``self.state``.
        """
        with self.perf.scope("observe"):
            self._observation_manager.commit()

    # -- Final observations and reset ----------

    def _capture_final_obs(self, env_ids: torch.Tensor) -> FinalObs:
        return self._observation_manager.preview(env_ids)

    def reset(self, env_ids: torch.Tensor, sim_reset_ids: torch.Tensor | None = None) -> None:
        """Reset episode lanes fully and sim-reset the rest in one pass.

        ``env_ids`` and ``sim_reset_ids`` are integer torch tensors (the
        manager frontend's public currency).

        Episode lanes (``env_ids``) run episode_reset events before manager
        resets; sim-reset lanes (``ctx.sim_reset_requested`` set
        mid-transition) skip them — with no lane terminating, they would not
        change any state. Both sets join one reset-kernel run: command
        ``reset`` hooks (with ``episode_reset`` marking episode lanes)
        resample lane state, the configured sim reset terms rewrite simulator
        rows, and kernel inputs are reread once for the union. Simulator-only
        resets do not publish a new observation at the same control time;
        ordinary compute calls retain the published window until the next step
        appends its endpoint. Episode-reset lanes instead publish a first frame
        on the next compute call.

        Nonempty current episodes finish before their reductions are cleared;
        zero-step resets produce no samples. Read ``state.episode_metrics``
        after the final reset in this boundary and record it once before the
        next step/initialization. Multiple resets append to the same outputs.
        """
        env_ids = _validate_reset_ids(env_ids, "env_ids").to(device=self.device, dtype=torch.long)
        if sim_reset_ids is not None:
            sim_reset_ids = _validate_reset_ids(sim_reset_ids, "sim_reset_ids").to(device=self.device, dtype=torch.long)
            if env_ids.numel() and sim_reset_ids.numel():
                # Episode reset wins when the public caller supplies overlapping sets.
                sim_reset_ids = sim_reset_ids[~torch.isin(sim_reset_ids, env_ids)]
        self._final_obs = None
        self._reset_rows(env_ids, sim_reset_ids)

    def _clear_failed_rewards(self) -> None:
        self._reward_manager.clear_failed_rewards(self.engine_error_mask)

    def _reset_done_envs(self, *, capture_final_obs: bool = False) -> None:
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
            self._prepare_episode_reset(env_ids, capture_final_obs)
        with self.perf.scope("reset_envs"):
            self._reset_rows(
                env_ids,
                None if not sim_reset_ids.numel() else sim_reset_ids,
            )

    def _reset_rows(self, env_ids: torch.Tensor, sim_reset_ids: torch.Tensor | None = None) -> None:
        """Torch-control-plane reset shared by the public wrapper and the
        internal auto-reset flow."""
        if env_ids.numel():
            self._reset_manager.reset_episode(env_ids)
            if self._event_manager is not None:
                self._event_manager.reset(env_ids)
            # The first formal reset precedes observation allocation. New
            # storage starts with every history marked for repeat-fill.
            if self._observations_ready:
                self._observation_manager.reset(env_ids)
            with self.perf.scope("action_reset"):
                self._action_manager.reset(env_ids)
        # Bool (K,) flags align with the merged env_ids: True for full episode
        # resets (also initialization/explicit restarts), False for sim-only
        # resets that continue the episode. They do not encode termination.
        # Context remains whole-batch and never carries reset-pass scratch.
        episode_ids = env_ids
        episode_reset = torch.ones_like(env_ids, dtype=torch.bool)
        if sim_reset_ids is not None and sim_reset_ids.numel():
            episode_reset = torch.cat([episode_reset, torch.zeros_like(sim_reset_ids, dtype=torch.bool)])
            env_ids = torch.cat([env_ids, sim_reset_ids])
        if env_ids.numel():
            self._reset_sim_rows(env_ids, episode_reset)
        if episode_ids.numel():
            self._episode_steps.index_fill_(0, episode_ids, 0)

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
                buffer.index_fill_(0, env_ids, 0.0)
        with self.perf.scope("apply_sim_reset"):
            self._reset_manager.reset_sim(env_ids, episode_reset)
        with self.perf.scope("reset_read_inputs"):
            self._sim_reads.execute(env_ids)

    def reset_observation(self, state: ArrayEnvState, env_ids: torch.Tensor) -> None:
        """Repeat-fill explicit episode-reset rows without advancing other lanes."""
        with self.perf.scope("observe"):
            self._observation_manager.publish_reset(env_ids)

    # -- Program assembly and state views ----------

    def _build_manager_kernels(self) -> ManagerKernels:
        from motrix_env_core.manager.executor import TorchManagerExecutor

        reward_cfgs = self.cfg.reward_cfgs()
        self._compiled_manager_program = self._program_resolver.build(
            context=self._manager_context,
            action_layout=self._action_manager.layout,
            reward_cfgs=reward_cfgs,
            reward_terms=self._reward_manager.terms,
            metric_terms=self._metrics_manager.terms,
            termination_terms=self._termination_manager.terms,
            observation_groups=self._observation_manager.groups,
            observation_spec=self._observation_manager.spec,
        )
        reward_weights = torch.tensor(
            [float(reward_cfgs[term.name].weight) for term in self._compiled_manager_program.layout.rewards],
            dtype=torch.float32,
        )
        self._torch_executor = TorchManagerExecutor(
            self._compiled_manager_program,
            reward_weights=reward_weights,
            action_manager=self._action_manager,
            event_manager=self._event_manager,
            observation_manager=self._observation_manager,
            metrics_manager=self._metrics_manager,
        )
        return self._torch_executor.kernels()

    def _make_kernel_buffers(self) -> tuple[torch.Tensor, ...]:
        # Per-term buffers were allocated by the managers in declaration
        # order at construction; the resolver's layout indices follow the
        # same order.
        buffers = (
            self._reward_manager.term_rewards,
            self._reward_manager.weighted_term_rewards,
            self._termination_manager.term_masks,
        )
        self._kernel_buffers = buffers
        return buffers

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
                for name, value in self._metrics_manager.metrics.items()
            }
        )
        return metrics

    def _refresh_sim_reads(self, env_ids: torch.Tensor | None = None) -> None:
        """Refresh the simulator-backed kernel inputs in place.

        One native batch read rewrites the simulator-owned arena; ``env_ids``
        refreshes only the selected rows (post-reset rereads).
        """
        with self.perf.scope("sim_read"):
            self._sim_reads.execute(env_ids)
