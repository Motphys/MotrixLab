# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Independent episode and simulator reset schedules over the same live context."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from motrix_env_core.manager.compilation import apply_default_thread_cap, compile_options
from motrix_env_core.manager.control import ActuatorControlManager
from motrix_env_core.manager.terms import BaseTerm
from motrix_env_core.perf import active_perf_scope
from motrix_env_core.sim.write import SimWrite

if TYPE_CHECKING:
    from motrix_env_core.manager.resolver import ResolvedResetProgram, TermCall
    from motrix_env_core.sim.backend import SimBackend


@dataclass(slots=True, init=False)
class SimResetTerm(BaseTerm[Callable[..., None]]):
    """Internal reset dispatch lowered from a validated sim_reset EventTerm."""

    writes: dict[str, SimWrite]

    def __init__(
        self,
        dispatch: Callable[..., None],
        *args: Any,
        writes: dict[str, SimWrite],
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.writes = dict(writes)
        BaseTerm.__init__(self, dispatch, *args, kwargs=kwargs)

    def __post_init__(self) -> None:
        BaseTerm.__post_init__(self)
        if not isinstance(self.writes, dict):
            raise TypeError("Reset term writes must be a dict.")


class ResetManager:
    """Own both reset kernels and the simulator write program.

    Construction only needs the shape-independent reset program, before any
    observation layout exists. Reset hooks and terms operate on compact selected
    rows; the backend receives the scattered persistent write buffers.
    """

    def __init__(
        self,
        terms: dict[str, SimResetTerm],
        sim: SimBackend,
        reset_program: ResolvedResetProgram,
        compile: bool = True,
        *,
        reset_metrics: Callable[[torch.Tensor], None],
        controls: ActuatorControlManager | None = None,
    ) -> None:
        self.terms = terms
        self.writes = {name: term.writes for name, term in terms.items()}
        self.ctx = reset_program.context
        self.sim_states = reset_program.sim_states
        self.command_reset_hooks = reset_program.command_reset_hooks
        self.sim_reset_terms = reset_program.sim_reset_terms
        self.compile_enabled = compile
        flat_writes: dict[str, SimWrite] = {}
        for term_name, term_writes in self.writes.items():
            for output_name, write in term_writes.items():
                key = f"{term_name}.{output_name}"
                if key in flat_writes:
                    raise ValueError(f"Duplicate simulator reset write key {key!r}.")
                flat_writes[key] = write
        self._controls = controls
        # Reset motion state; events explicitly replace any per-world physical parameters.
        self.program = sim.compile_writes(flat_writes, reset=True, reset_overrides=False)
        self.buffers = tuple(
            self.program.buffer(f"{term_name}.{output_name}")
            for term_name, term_writes in self.writes.items()
            for output_name in term_writes
        )
        apply_default_thread_cap(self.ctx.env_id.numel())
        self._episode_reset_kernel = self._build_episode_reset_kernel(reset_program.episode_reset_calls, reset_metrics)
        self._sim_reset_kernel: Callable[[torch.Tensor, torch.Tensor], None] | None = None

    def _build_episode_reset_kernel(
        self, calls: tuple[TermCall, ...], reset_metrics: Callable[[torch.Tensor], None]
    ) -> Callable[[torch.Tensor], None]:
        if not calls:
            return reset_metrics
        ctx = self.ctx
        sim_states = self.sim_states

        def kernel(ids: torch.Tensor) -> None:
            for call in calls:
                call.invoke(ctx, ids, sim_states=sim_states)
            reset_metrics(ids)

        if not self.compile_enabled:
            return kernel
        compiled = torch.compile(kernel, dynamic=True, options=compile_options())

        def run(ids: torch.Tensor) -> None:
            # Keep Dynamo metadata off caller-owned reset IDs.
            ids = ids.detach()
            torch._dynamo.maybe_mark_dynamic(ids, 0)
            compiled(ids)

        return run

    def reset_episode(self, env_ids: torch.Tensor) -> None:
        """Run episode events, reset private reward state, then stage completed metrics."""
        self._episode_reset_kernel(env_ids)

    def reset_sim(self, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        """Run command resets, compact outputs, scatter, then backend reset.

        Failed hooks or terms do not execute the backend and may leave scratch
        prefixes partially written. Independent term scratch keeps unsorted
        selections from overwriting values still needed by other rows.
        """
        ids = env_ids.detach().to(device=self.ctx.env_id.device, dtype=torch.int64).contiguous()
        with active_perf_scope("reset_kernel"):
            if self.command_reset_hooks or self.sim_reset_terms:
                if self._sim_reset_kernel is None:
                    self._sim_reset_kernel = self._build_sim_reset_kernel()
                self._sim_reset_kernel(ids, episode_reset)
        with active_perf_scope("backend_apply"):
            self.program.execute(env_ids)
        if self._controls is not None:
            self._controls.reset(env_ids)

    def _build_sim_reset_kernel(self) -> Callable[[torch.Tensor, torch.Tensor], None]:
        """Compile the reset schedule as a dynamic gather-compact graph.

        The kernel receives the reset lanes' ids (``env_ids``, dynamic
        length K). Command ``reset`` hooks run against the live receiver
        instances and scatter their per-lane writes back through those ids;
        sim reset terms fill compact views over the first K rows of independent
        persistent scratch buffers. The kernel scatters these disjoint sources
        to the selected original rows of the backend write buffers.
        Terms must fill their declared outputs completely; failed dispatches do not
        execute the backend and may leave write-buffer scratch partially written.
        Only selected lanes are computed, with a symbolic compact axis where supported.
        Terms use default Torch random draws through ``ctx.rand`` inside the numerical graph.
        """
        ctx = self.ctx
        sim_states = self.sim_states
        reset_buffers = self.buffers
        compact_buffers = tuple(torch.empty_like(buffer) for buffer in reset_buffers)
        command_reset_hooks = self.command_reset_hooks
        write_plan = tuple(
            (
                reset.call,
                tuple(compact_buffers[reset.output_offset + index] for index in range(len(writes))),
                tuple(writes),
            )
            for reset, writes in zip(self.sim_reset_terms, self.writes.values(), strict=True)
        )

        def kernel(
            env_ids: torch.Tensor,
            episode_reset: torch.Tensor,
        ) -> None:
            for hook in command_reset_hooks:
                receiver = ctx.commands[hook.receiver_key]
                hook.function(receiver, ctx, env_ids, episode_reset)
            for call, buffers, fields in write_plan:
                sim_writes = {name: buffer[: env_ids.shape[0]] for name, buffer in zip(fields, buffers, strict=True)}
                call.invoke(ctx, env_ids, sim_states=sim_states, sim_writes=sim_writes)
            for buffer, compact_buffer in zip(reset_buffers, compact_buffers, strict=True):
                # Keep native destinations disjoint from term scratch: AOT alias
                # replay cannot safely combine dynamic compact views and arena
                # views of those same native buffers in one mutation graph.
                compact = compact_buffer[: env_ids.shape[0]]
                buffer.index_copy_(0, env_ids, compact)

        if self.compile_enabled:
            kernel = torch.compile(kernel, dynamic=True, options=compile_options())

        def wrapper(ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
            # Full-batch resets in small environments can legitimately force
            # specialization (e.g. K=N=2). Permit those guards while keeping
            # ordinary compact row counts symbolic across reset calls.
            torch._dynamo.maybe_mark_dynamic(ids, 0)
            torch._dynamo.maybe_mark_dynamic(episode_reset, 0)
            kernel(ids, episode_reset)

        return wrapper


__all__ = ["SimResetTerm", "ResetManager"]
