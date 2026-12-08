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
from motrix_env_core.sim.write import SimWrite, WriteProgram

if TYPE_CHECKING:
    from motrix_env_core.sim.backend import SimBackend
    from motrix_env_core.torch_manager.runtime import ManagerKernels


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


@dataclass
class SimResetRuntime:
    """Compiled reset-mode write program, descriptors, and output buffers."""

    program: WriteProgram
    terms: dict[str, ResetTerm]
    writes: dict[str, dict[str, SimWrite]]
    buffers: tuple[torch.Tensor, ...]

    @classmethod
    def create(
        cls,
        terms: dict[str, ResetTerm],
        sim: SimBackend,
    ) -> SimResetRuntime:
        """Compile validated, lowered reset events into one backend program."""
        writes = {name: term.writes for name, term in terms.items()}
        flat_writes: dict[str, SimWrite] = {}
        for term_name, term_writes in writes.items():
            for output_name, write in term_writes.items():
                key = f"{term_name}.{output_name}"
                if key in flat_writes:
                    raise ValueError(f"Duplicate simulator reset write key {key!r}.")
                flat_writes[key] = write
        program = sim.compile_writes(flat_writes, reset=True)
        buffers = tuple(
            program.buffer(f"{term_name}.{output_name}")
            for term_name, term_writes in writes.items()
            for output_name in term_writes
        )
        return cls(program=program, terms=terms, writes=writes, buffers=buffers)

    def apply(
        self,
        kernels: ManagerKernels,
        env_ids: torch.Tensor,
        episode_reset: torch.Tensor,
    ) -> None:
        """Materialize compact term outputs, scatter them, and execute reset."""
        with active_perf_scope("reset_kernel"):
            kernels.reset_kernel(env_ids, episode_reset, self.buffers)
        for buffer in self.buffers:
            compact = buffer[: env_ids.numel()].clone()
            buffer[env_ids] = compact
        with active_perf_scope("backend_apply"):
            self.program.execute(env_ids)


__all__ = ["ResetTerm", "SimResetRuntime"]
