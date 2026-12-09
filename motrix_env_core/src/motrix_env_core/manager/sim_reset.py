# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Manager-owned simulator reset writes, terms, and output buffers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from motrix_env_core.manager.terms import BaseTerm
from motrix_env_core.perf import active_perf_scope
from motrix_env_core.sim.write import SimWrite

if TYPE_CHECKING:
    from motrix_env_core.manager.resolver import ResolvedResetProgram
    from motrix_env_core.sim.backend import SimBackend


@dataclass(slots=True, init=False)
class ResetTerm(BaseTerm):
    """Internal reset dispatch lowered from a validated reset-mode EventTerm."""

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
    """Own reset calls, backend writes, buffers, and their compiled schedule.

    Construction only needs the shape-independent reset program, before any
    observation layout exists. Reset hooks and terms operate on compact selected
    rows; the backend receives the scattered persistent write buffers.
    """

    def __init__(
        self,
        terms: dict[str, ResetTerm],
        sim: SimBackend,
        reset_program: ResolvedResetProgram,
        compile: bool = True,
    ) -> None:
        # Local imports keep the resolver -> env -> reset module dependency and
        # the Torch executor's manager imports out of module initialization.
        from motrix_env_core.torch_manager.runtime import _apply_default_thread_cap

        self.terms = terms
        self.writes = {name: term.writes for name, term in terms.items()}
        self.ctx = reset_program.context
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
        self.program = sim.compile_writes(flat_writes, reset=True)
        self.buffers = tuple(
            self.program.buffer(f"{term_name}.{output_name}")
            for term_name, term_writes in self.writes.items()
            for output_name in term_writes
        )
        self._reset_kernel: Callable[[torch.Tensor, torch.Tensor], None] | None = None
        _apply_default_thread_cap(self.ctx.env_id.numel())

    def reset(self, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
        """Run command resets, compact outputs, scatter, then backend reset.

        Failed hooks or terms do not execute the backend and may leave scratch
        prefixes partially written. Clone each prefix before scatter so an
        unsorted selection cannot overwrite values still needed by other rows.
        """
        ids = env_ids.detach().to(device=self.ctx.env_id.device, dtype=torch.int64).contiguous()
        with active_perf_scope("reset_kernel"):
            if self.command_reset_hooks or self.sim_reset_terms:
                if self._reset_kernel is None:
                    self._reset_kernel = self._build_compiled_reset()
                self._reset_kernel(ids, episode_reset)
        for buffer in self.buffers:
            compact = buffer[: ids.numel()].clone()
            buffer[ids] = compact
        with active_perf_scope("backend_apply"):
            self.program.execute(env_ids)

    def _build_compiled_reset(self) -> Callable[[torch.Tensor, torch.Tensor], None]:
        """Compile the reset schedule as a dynamic gather-compact graph.

        The kernel receives the reset lanes' ids (``env_ids``, dynamic
        length K). Command ``reset`` hooks run against the live receiver
        instances and scatter their per-lane writes back through those ids;
        sim reset terms fill compact views over the first K rows of the persistent
        backend write buffers. ResetManager clones that prefix before scattering
        to the selected original rows, preserving unsorted selection semantics.
        Terms must fill their declared outputs completely; failed dispatches do not
        execute the backend and may leave write-buffer scratch partially written.
        Only selected lanes are computed, with a symbolic compact axis where supported.
        Terms use default Torch random draws through ``ctx.rand`` inside the numerical graph.
        """
        from motrix_env_core.torch_manager.runtime import _compile_options

        ctx = self.ctx
        reset_buffers = self.buffers
        command_reset_hooks = self.command_reset_hooks
        write_plan = tuple(
            (
                reset.call,
                tuple(reset_buffers[reset.output_offset + index] for index in range(len(writes))),
                tuple(writes),
            )
            for reset, writes in zip(self.sim_reset_terms, self.writes.values(), strict=True)
        )

        def kernel(
            env_ids: torch.Tensor,
            episode_reset: torch.Tensor,
            writes_by_term: tuple[dict[str, torch.Tensor], ...],
        ) -> None:
            for hook in command_reset_hooks:
                receiver = ctx.commands[hook.receiver_key]
                hook.function(receiver, ctx, env_ids, episode_reset)
            for (call, _buffers, _fields), sim_writes in zip(write_plan, writes_by_term, strict=True):
                call.invoke(ctx, env_ids, sim_writes)

        if self.compile_enabled:
            kernel = torch.compile(kernel, dynamic=True, options=_compile_options(self.ctx.env_id.device))

        last_count: int | None = None
        writes_by_term: tuple[dict[str, torch.Tensor], ...] = ()

        def wrapper(ids: torch.Tensor, episode_reset: torch.Tensor) -> None:
            nonlocal last_count, writes_by_term
            torch._dynamo.mark_dynamic(ids, 0)
            torch._dynamo.mark_dynamic(episode_reset, 0)
            count = ids.shape[0]
            if count != last_count:
                writes_by_term = tuple(
                    {name: buffer[:count] for name, buffer in zip(fields_, buffers, strict=True)}
                    for _call, buffers, fields_ in write_plan
                )
                # Mark compact views before tracing so graph breaks cannot
                # conflate their row count with fixed full-batch/field widths.
                for sim_writes in writes_by_term:
                    for output in sim_writes.values():
                        torch._dynamo.mark_dynamic(output, 0)
                        for dim in range(1, output.ndim):
                            torch._dynamo.mark_static(output, dim)
                last_count = count
            kernel(ids, episode_reset, writes_by_term)

        return wrapper


__all__ = ["ResetTerm", "ResetManager"]
