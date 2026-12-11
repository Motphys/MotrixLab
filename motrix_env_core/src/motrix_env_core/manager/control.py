# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Manager-owned actuator request routing; native control queries remain applied reads."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import torch

from motrix_env_core.config.scene.actuator import RefActuatorCfg
from motrix_env_core.config.scene.base import BodyCfg, SceneCfg
from motrix_env_core.manager.compilation import apply_default_thread_cap, compile_options
from motrix_env_core.manager.control_delay import ActuatorDelayGroup, ActuatorDelayRuntime, ControlBinding
from motrix_env_core.sim.backend import SimBackend
from motrix_env_core.sim.read import ActuatorCtrlQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, SimWrite, WriteProgram


class ActuatorControlManager:
    """Bind Action requests and submit applied native controls.

    Selectors resolve only names and canonical actuator columns. No joint,
    transmission, gain or actuator-kind facts enter this component. If all lag
    maxima are zero, native programs and buffers pass through unchanged. With
    delay enabled, call ``reset`` after native reset to seed histories before
    staging requests or advancing the control clock.
    """

    def __init__(
        self,
        sim: SimBackend,
        scene: SceneCfg,
        num_envs: int,
        *,
        compile: bool = True,
    ) -> None:
        self._sim = sim
        self._num_envs = num_envs
        self._compile = compile
        self._columns = {name: index for index, name in enumerate(sim.entity_map.actuator_names)}
        resolved = []
        occupied: set[int] = set()
        for entity, body in scene.iter_objs():
            if not isinstance(body, BodyCfg) or not body.actuators:
                continue
            if entity not in sim.entity_map.entities:
                raise ValueError(f"Actuator delay entity {entity!r} is unknown in the scene mapping.")
            actuators = sim.entity_map.entities[entity].actuators
            new_names = {name for name, cfg in body.actuators.items() if not isinstance(cfg, RefActuatorCfg)}
            # Ref declarations preserve imported actuators; new-only declarations
            # replace them. The compiled mapping is the physical collection, so
            # subtract new declaration keys rather than inspecting backend XML.
            imported = tuple(name for name in actuators if name not in new_names)
            for key, cfg in body.actuators.items():
                name = f"{entity}/{key}"
                context = f"Actuator delay group {name!r}"
                cfg.validate()
                local_names = cfg.select_names(imported, context=context) if isinstance(cfg, RefActuatorCfg) else (key,)
                if not local_names:
                    raise ValueError(f"{context} must select at least one actuator.")
                unknown = tuple(target for target in local_names if target not in actuators)
                if unknown:
                    raise ValueError(f"{context} selects unknown actuator names: {unknown}.")
                targets = tuple(actuators[target] for target in local_names)
                unknown_engine = tuple(target for target in targets if target not in self._columns)
                if unknown_engine:
                    raise ValueError(f"{context} selects unknown canonical actuator names: {unknown_engine}.")
                indices = tuple(self._columns[target] for target in targets)
                if len(set(indices)) != len(indices) or occupied.intersection(indices):
                    raise ValueError(f"{context} overlaps another group or repeats an actuator.")
                occupied.update(indices)
                if cfg.delay_max_lag > 0:
                    resolved.append(
                        ActuatorDelayGroup(
                            name, torch.tensor(indices, dtype=torch.int64), cfg.delay_min_lag, cfg.delay_max_lag
                        )
                    )
        self._runtime: ActuatorDelayRuntime | None = None
        self._prephysics_bound = False
        if not resolved:
            return
        apply_default_thread_cap(num_envs)
        runtime = ActuatorDelayRuntime(num_envs, len(self._columns), tuple(resolved))
        self._runtime = runtime
        self._rows = torch.arange(num_envs)
        full_selection = ActuatorSelector(entity=None)
        self._initial_reads = sim.compile_reads({"controls": ActuatorCtrlQuery(selection=full_selection)})
        self._step_writes = sim.compile_writes(
            {"controls": CtrlTargetsWrite(selection=full_selection)}, forward_kinematics=False
        )
        self._advance_kernel = self._build_advance(self._step_writes.buffer("controls"))

    def _build_advance(self, applied_buffer: torch.Tensor) -> Callable[[], None]:
        runtime = self._runtime

        def advance() -> None:
            runtime.advance()
            applied_buffer.copy_(runtime.applied)

        return self._compile_kernel(advance)

    def _compile_kernel(self, kernel: Callable[..., None]) -> Callable[..., None]:
        return torch.compile(kernel, dynamic=True, options=compile_options()) if self._compile else kernel

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Seed selected histories from actual controls after native reset.

        The native reset plan has already submitted these controls; this only
        backfills internal state. Unselected rows retain their pending requests.
        """
        runtime = self._runtime
        if runtime is None:
            return
        self._initial_reads.execute(env_ids)
        rows = self._rows if env_ids is None else env_ids
        runtime.reset_bindings(rows, self._initial_reads.view("controls"), ())

    def _split_writes(self, writes: Mapping[str, SimWrite]) -> tuple[dict[str, SimWrite], dict[str, ControlBinding]]:
        native: dict[str, SimWrite] = {}
        controls: dict[str, ControlBinding] = {}
        occupied: set[int] = set()
        for name, write in writes.items():
            if not isinstance(write, CtrlTargetsWrite):
                native[name] = write
                continue
            targets = write.selection.resolve(self._sim.entity_map, context=f"Control write {name!r}")
            indices = tuple(self._columns[target] for target in targets)
            if occupied.intersection(indices):
                raise ValueError(f"Control write {name!r} has conflicting actuator targets within one program.")
            occupied.update(indices)
            values = torch.zeros((self._num_envs, len(indices)), dtype=torch.float32)
            controls[name] = ControlBinding(torch.tensor(indices, dtype=torch.int64), values)
        return native, controls

    def bind_prephysics_writes(
        self,
        writes: Mapping[str, SimWrite],
        *,
        forward_kinematics: bool = True,
    ) -> WriteProgram:
        """Bind the single step write plan, staging requests before ``advance``.

        With delay enabled, ``execute`` only stages requests; ``advance`` submits
        non-control writes and applied controls in one native program. Interval
        state writes execute before step computation, so step state writes take
        precedence at submission. Zero-lag programs retain ordinary native
        execution semantics.
        """
        if self._prephysics_bound:
            raise ValueError("The prephysics write plan may only be bound once.")
        runtime = self._runtime
        if runtime is None:
            program = self._sim.compile_writes(writes, forward_kinematics=forward_kinematics)
            self._prephysics_bound = True
            return program
        native, controls = self._split_writes(writes)
        # Submit every actuator, retaining reset values for columns not selected
        # by Actions. Avoid reserving a public write name.
        applied_key = "__applied_controls"
        while applied_key in writes:
            applied_key += "_"
        native[applied_key] = CtrlTargetsWrite(selection=ActuatorSelector(entity=None))
        native_program = self._sim.compile_writes(native, forward_kinematics=forward_kinematics)
        bindings = tuple(controls.values())

        def route(rows: torch.Tensor) -> None:
            runtime.write_bindings(rows, bindings)

        program = _ControlWriteProgram(
            native_program,
            {name: binding.values for name, binding in controls.items()},
            self._rows,
            self._compile_kernel(route),
        )
        self._step_writes = native_program
        self._advance_kernel = self._build_advance(native_program.buffer(applied_key))
        self._prephysics_bound = True
        return program

    def advance(self) -> None:
        """Advance once per control tick, before its native physics substeps."""
        if self._runtime is None:
            return
        self._advance_kernel()
        self._step_writes.execute()


class _ControlWriteProgram(WriteProgram):
    def __init__(
        self,
        native: WriteProgram,
        controls: dict[str, torch.Tensor],
        rows: torch.Tensor,
        route: Callable[[torch.Tensor], None],
    ) -> None:
        self._native = native
        self._controls = controls
        self._rows = rows
        self._route = route

    def buffer(self, name: str) -> torch.Tensor:
        if name in self._controls:
            return self._controls[name]
        return self._native.buffer(name)

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        rows = self._rows if env_ids is None else env_ids
        torch._dynamo.maybe_mark_dynamic(rows, 0)
        self._route(rows)
