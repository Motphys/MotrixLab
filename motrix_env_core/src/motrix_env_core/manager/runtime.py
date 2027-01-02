# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from inspect import signature
from typing import TYPE_CHECKING, Any, get_type_hints

import torch

from motrix_env_core.manager.actions import (
    ActionManager,
    collect_action_simbindings,
)
from motrix_env_core.manager.commands import CommandManager, CommandTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext, is_context_annotation
from motrix_env_core.manager.control import ActuatorControlManager
from motrix_env_core.manager.events import EventManager, EventRuntime
from motrix_env_core.manager.observations import (
    ObservationManager,
    ObservationRuntime,
    assemble_observation_terms,
    sample_initial_observations,
)
from motrix_env_core.manager.parameter_tree import iter_parameter_leaves
from motrix_env_core.manager.reset import ResetManager
from motrix_env_core.manager.shared import build_shared_data
from motrix_env_core.manager.terms import BaseTerm, materialize_parameter, validate_model_declaration_value
from motrix_env_core.perf import Perf
from motrix_env_core.sim import (
    ModelQuery,
    ReadProgram,
    SimDataQuery,
)
from motrix_env_core.sim.backend import RenderConfig, SimBackend
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.write import SimWrite, WriteProgram

if TYPE_CHECKING:
    from motrix_env_core.manager.env import ManagerBasedEnvCfg
    from motrix_env_core.manager.executor import ManagerKernels
    from motrix_env_core.manager.resolver import ManagerTermResolver, ResolvedManagerProgram, TermCall


def _collect_model_queries(
    cfg: ManagerBasedEnvCfg,
    action_simbindings: Mapping[str, Mapping[str, SimModelDeclaration | SimDataQuery | SimWrite]],
) -> tuple[ModelQuery, ...]:
    """Merge host declarations using the same action snapshot as final binding."""
    required: dict[ModelQuery, None] = {}
    for declarations in action_simbindings.values():
        for value in declarations.values():
            if isinstance(value, ModelQuery) and value not in required:
                required[value] = None
    for params in cfg.functional_parameters():
        for _, value in iter_parameter_leaves(params, path="params"):
            if isinstance(value, ModelQuery):
                required[value] = None
    return tuple(required)


class ManagerRuntime:
    """Environment-local task execution. Frontends own clocks, failure policy and publication timing."""

    def __init__(
        self,
        cfg: ManagerBasedEnvCfg,
        num_envs: int,
        backend: str | None,
        seed: int | None,
        *,
        render: RenderConfig,
        perf: Perf,
        common_steps: torch.Tensor,
        sim_failed: torch.Tensor,
        build_extension: Callable[[BuildContext], tuple[SimDataQuery, ...]] | None = None,
    ) -> None:
        self.cfg = cfg
        self.num_envs = num_envs
        self.perf = perf
        self.device = common_steps.device
        self._build_seed = 1 if seed is None else seed
        from motrix_env_core.manager.random import RandomSource

        # Root Torch seeding belongs to the training entry point, not env construction.
        self._random = RandomSource()
        from motrix_env_core.sim.registry import resolve_env_backend

        factory = resolve_env_backend(backend if backend is not None else cfg.backend)
        # Construction compiles the scene inside the backend: no compiled
        # artifact crosses the boundary.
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
        # shared data -> commands -> actions -> events -> frontend terms -> observations.
        # Action declarations were captured before model compilation; runtimes are constructed below.
        # Event and numerical factories see the complete action and command collections.
        self._actuator_controls = ActuatorControlManager(self.sim, cfg.scene, self.num_envs)
        self._allocate_manager_state()
        self._build_managers()

        self._observation_terms = assemble_observation_terms(cfg, self._build_context())
        extra = build_extension(self._build_context()) if build_extension is not None else ()
        self._compile_simulator_reads(extra)
        self._bind_action_sim()
        self._bind_command_sim()
        from motrix_env_core.manager.resolver import ManagerProgramResolver

        self._manager_context = self._make_context(common_steps, sim_failed)
        self._check_task_terms()
        self.term_resolver = self._make_term_resolver()
        self._program_resolver = ManagerProgramResolver(
            read_views={key: self._sim_reads.view(key) for key in self._sim_reads.keys},
            term_resolver=self.term_resolver,
        )
        self._event_manager.bind_calls(self._term_query_keys, self._resolved_sim_model_params, sim=self.sim)
        sim_reset_terms = self._event_manager.sim_reset_terms()
        self._observation_calls = {
            group: {name: self.term_resolver.resolve_observation(group, name, term) for name, term in terms.items()}
            for group, terms in self._observation_terms.items()
        }
        self._reset_program = self._program_resolver.resolve_reset_program(
            context=self._manager_context,
            episode_reset_calls=self._reset_calls(),
            observation_terms=self._observation_terms,
            sim_reset_terms=sim_reset_terms,
        )
        self._reset_manager = ResetManager(
            sim_reset_terms,
            self.sim,
            self._reset_program,
            reset_metrics=self._reset_metrics,
            controls=self._actuator_controls,
        )
        self._observations_ready = False

    @property
    def program(self) -> ResolvedManagerProgram:
        if self._compiled_manager_program is None:
            raise RuntimeError("Manager layout is available after reset() builds the manager kernels.")
        return self._compiled_manager_program

    def _make_term_resolver(self) -> ManagerTermResolver:
        from motrix_env_core.manager.resolver import ManagerTermResolver

        return ManagerTermResolver(self._term_query_keys, self._resolved_sim_model_params)

    def _reset_calls(self) -> tuple[TermCall, ...]:
        for name, event in self._event_manager.terms.items():
            if event.reset_mode == "episode_reset":
                raise ValueError(f"events.{name}.reset_mode requires ManagerBasedRLEnv")
        return ()

    def _reset_metrics(self, env_ids: torch.Tensor) -> None:
        """Task-local metrics are owned and reset by their terms."""

    def _context_inputs(
        self, common_steps: torch.Tensor, sim_failed: torch.Tensor, metrics: Mapping[str, torch.Tensor]
    ) -> dict[str, Any]:
        return dict(
            env_id=torch.arange(self.num_envs, dtype=torch.int64),
            shared=self._shared,
            actions=dict(self._action_manager.terms),
            commands=dict(self._command_manager.terms),
            metrics=dict(metrics),
            dt=float(self.cfg.ctrl_dt),
            rand=self._random,
            sim_reset_requested=self._sim_reset_requested,
            common_steps=common_steps,
            max_common_steps=self.cfg.max_common_steps,
            sim_failed=sim_failed,
        )

    def _make_context(self, common_steps: torch.Tensor, sim_failed: torch.Tensor) -> ManagerContext:
        return ManagerContext(**self._context_inputs(common_steps, sim_failed, self._command_manager.metrics))

    def read_view(self, query: SimDataQuery) -> torch.Tensor:
        """Borrow a previously declared extension input."""
        return self._sim_reads.view(self._term_query_keys[query])

    def _check_task_terms(self) -> None:
        def check(name: str, callback: Callable[..., Any]) -> None:
            parameters = tuple(signature(callback).parameters)
            if parameters:
                annotation = get_type_hints(callback).get(parameters[0])
                if is_context_annotation(annotation) and not isinstance(self._manager_context, annotation):
                    raise TypeError(
                        f"{name} requires {annotation.__name__}, got {type(self._manager_context).__name__}."
                    )

        for name, action in self._action_manager.terms.items():
            check(f"actions.{name}.process", action.process)
        for name, command in self._command_manager.terms.items():
            for hook in (command.update, command.advance, command.reset):
                check(f"commands.{name}.{hook.__name__}", hook)
        for name, event in self._event_manager.terms.items():
            check(f"events.{name}", event.function)
            if isinstance(event.dispatch, EventRuntime):
                check(f"events.{name}.reset", event.dispatch.reset)
        for group, terms in self._observation_terms.items():
            for name, term in terms.items():
                label = f"observations.{group}.{name}"
                if isinstance(term.dispatch, ObservationRuntime):
                    check(label, term.dispatch.compute)
                    check(f"{label}.reset", term.dispatch.reset)
                else:
                    check(label, term.dispatch)

    def _allocate_manager_state(self) -> None:
        self._resolved_sim_model_params: dict[SimModelDeclaration, Any] = {}
        self._prephysics_writes: WriteProgram | None = None
        self._action_buffers: dict[str, torch.Tensor] = {}
        self._manager_kernels: ManagerKernels | None = None
        self._sim_reset_requested = torch.zeros((self.num_envs, 1), dtype=torch.bool)
        self._compiled_manager_program: ResolvedManagerProgram | None = None

    def _build_managers(self) -> None:
        cfg = self.cfg
        self._shared = build_shared_data(
            cfg.shared_cfgs(),
            BuildContext(cfg=cfg, actions={}, commands={}, num_envs=self.num_envs, seed=self._build_seed),
        )
        self._command_manager = CommandManager(
            cfg.command_cfgs(),
            build_context=self._build_context(actions={}, commands={}),
            num_envs=self.num_envs,
        )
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
        self._event_manager = EventManager(cfg.event_cfgs(), manager_context)
        self._compile_prephysics_writes()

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
        for event_name, writes in self._event_manager.step_write_declarations().items():
            for key, write in writes.items():
                compiled_key = f"events[{event_name!r}].{key}"
                if compiled_key in merged:
                    raise ValueError(f"Duplicate pre-physics write key {key!r} declared by step event {event_name!r}.")
                merged[compiled_key] = write
                event_keys.setdefault(event_name, {})[key] = compiled_key
        self._prephysics_writes = self._actuator_controls.bind_prephysics_writes(merged) if merged else None
        if self._prephysics_writes is None:
            return
        self._action_buffers = {name: self._prephysics_writes.buffer(name) for name in action_writes}
        self._event_manager.bind_step_buffers(
            {
                event_name: {key: self._prephysics_writes.buffer(compiled_key) for key, compiled_key in keys.items()}
                for event_name, keys in event_keys.items()
            }
        )

    def _bind_model_declaration(self, declaration: SimModelDeclaration, *, context: str) -> None:
        """Resolve each numerical declaration once into the environment-owned binding table."""
        if declaration not in self._resolved_sim_model_params:
            value = validate_model_declaration_value(declaration.resolve(self._model, context=context), context=context)
            self._resolved_sim_model_params[declaration] = materialize_parameter(value, self.device)

    def _numerical_terms(self) -> Iterator[tuple[str, BaseTerm]]:
        for group_name, group in self._observation_terms.items():
            for name, term in group.items():
                yield f"observation.{group_name}.{name}", term

    def _compile_simulator_reads(self, extra: tuple[SimDataQuery, ...]) -> None:
        self._term_query_keys: dict[SimDataQuery, str] = {}
        declared: dict[str, SimDataQuery] = {}
        term_inputs = ((path, term.args, term.kwargs) for path, term in self._numerical_terms())
        command_inputs = (
            (f"command.{name}", (), declarations) for name, declarations in self._command_manager.simbindings.items()
        )
        event_inputs = ((f"event.{name}", term.args, term.kwargs) for name, term in self._event_manager.terms.items())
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
        for index, query in enumerate(extra):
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

    def _init_owned_state(self) -> None:
        if not self._observations_ready:
            # Startup events and initial reset hooks need a valid simulator snapshot.
            self._refresh_sim_reads()
            if self._event_manager.apply_startup(self._manager_context, sim_states=self._reset_program.sim_states):
                # Refresh once after all startup writes so reset hooks see the updated values.
                self._refresh_sim_reads()
        self._sim_reset_requested.zero_()

    def _finalize_initial_state(self) -> None:
        """Resolve observation storage from the first formally reset inputs."""
        for hook in self._reset_program.command_updates:
            hook.invoke(self._manager_context)
        if not self._observations_ready:
            self._initialize_observations()

    def _initialize_observations(self) -> None:
        """Sample once, build the observation kernels and publish the first frame."""
        groups, frames = sample_initial_observations(
            self.cfg,
            self._manager_context,
            self._observation_calls,
            sim_states=self._reset_program.sim_states,
        )
        self._observation_manager = ObservationManager(groups, self.num_envs)
        self._manager_kernels = self._build_manager_kernels()
        self._observation_manager.bind_observe_kernel(self._manager_kernels.observe_kernel)
        self._observation_manager.seed(frames)
        self._observations_ready = True

    # -- Control-step phases ----------

    def _apply_actions(self, actions: torch.Tensor) -> None:
        expected_shape = (self.num_envs, self._action_manager.space.shape[0])
        if actions.shape != expected_shape:
            raise ValueError(f"Expected action shape {expected_shape}, got {tuple(actions.shape)}.")
        if self._manager_kernels is None:
            # Pre-initialize callers exercise action-term processing only;
            # step events need the resolved context and fire from the kernel.
            self._action_manager.process_actions(self._manager_context, actions)
        else:
            with self.perf.scope("interval_events"):
                assert self._compiled_manager_program is not None
                self._event_manager.apply_interval(
                    self._compiled_manager_program.context,
                    self.cfg.ctrl_dt,
                    sim_states=self._compiled_manager_program.sim_states,
                )
            self._manager_kernels.prephysics_kernel(actions)

    def _advance_physics(self, result: torch.Tensor) -> None:
        """Submit held controls once and retain native batched physics stepping.

        Action process callbacks run once per policy step in prephysics,
        not inside the backend's physics-substep loop.
        """
        if self._prephysics_writes is not None:
            self._prephysics_writes.execute()
        if self.cfg.sim_substeps > 0:
            self._actuator_controls.advance()
        self.sim.step(self.cfg.sim_substeps, result=result)

    def advance_task(self) -> None:
        """Execute the task post-physics phase without transition outputs."""
        self._torch_executor.advance_task()

    def _reset_task_rows(self, env_ids: torch.Tensor) -> None:
        self._reset_manager.reset_episode(env_ids)
        self._event_manager.reset(env_ids)
        # The first formal reset precedes observation allocation. New
        # storage starts with every history marked for repeat-fill.
        if self._observations_ready:
            self._observation_manager.reset(env_ids)
        with self.perf.scope("action_reset"):
            self._action_manager.reset(env_ids)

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

    # -- Program assembly and state views ----------

    def _resolve_program(self) -> ResolvedManagerProgram:
        return self._program_resolver.build(
            context=self._manager_context,
            action_layout=self._action_manager.layout,
            observation_groups=self._observation_manager.groups,
            observation_spec=self._observation_manager.spec,
        )

    def _build_manager_kernels(self) -> ManagerKernels:
        from motrix_env_core.manager.executor import TorchManagerExecutor

        self._compiled_manager_program = self._resolve_program()
        self._torch_executor = TorchManagerExecutor(
            self._compiled_manager_program,
            action_manager=self._action_manager,
            event_manager=self._event_manager,
            observation_manager=self._observation_manager,
        )
        return self._torch_executor.kernels()

    def _refresh_sim_reads(self, env_ids: torch.Tensor | None = None) -> None:
        """Refresh the simulator-backed kernel inputs in place.

        One native batch read rewrites the simulator-owned arena; ``env_ids``
        refreshes only the selected rows (post-reset rereads).
        """
        with self.perf.scope("sim_read"):
            self._sim_reads.execute(env_ids)
