# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral coordination of effective parameter readbacks."""

import torch

from motrix_env_core.sim.read import ReadProgram, SimDataQuery
from motrix_env_core.sim.write import WriteProgram


class EffectiveParameterCache:
    """Share per-world invalidations without retaining readers or write inputs."""

    def __init__(self, num_envs: int, *, device: torch.device | str = "cpu") -> None:
        self.generations = torch.zeros(num_envs, dtype=torch.int64, device=device)

    def invalidate(self, env_ids: torch.Tensor | None = None) -> None:
        """Mark selected worlds changed after writes, resets or native mutations."""
        if env_ids is None:
            self.generations.add_(1)
            return
        if env_ids.dtype not in (torch.int32, torch.int64) or env_ids.ndim != 1:
            raise TypeError("Effective parameter env_ids must be a one-dimensional integer tensor.")
        ids = env_ids.to(device=self.generations.device, dtype=torch.int64)
        if torch.any(ids < 0) or torch.any(ids >= self.generations.numel()):
            raise IndexError("Effective parameter env_ids are out of range.")
        self.generations[ids] += 1


class CachedParameterReadProgram(ReadProgram):
    """Refresh a native parameter program only for dirty selected worlds.

    Storage and readback remain native-program-owned. Each wrapper tracks its
    own last-seen generations, so refreshing one reader cannot consume another
    reader's invalidations. Failed reads never commit generations.
    """

    def __init__(self, program: ReadProgram, cache: EffectiveParameterCache) -> None:
        self._program = program
        self._cache = cache
        self._generations = torch.full_like(cache.generations, -1)
        self._row_mask = torch.zeros_like(cache.generations, dtype=torch.bool)

    @property
    def arena_bytes(self) -> int:
        return self._program.arena_bytes

    @property
    def keys(self) -> tuple[str, ...]:
        return self._program.keys

    def query(self, key: str) -> SimDataQuery:
        return self._program.query(key)

    def view(self, key: str) -> torch.Tensor:
        return self._program.view(key)

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        if not self.keys:
            return
        if env_ids is None:
            self._row_mask.fill_(True)
        else:
            if env_ids.dtype not in (torch.int32, torch.int64) or env_ids.ndim != 1:
                raise TypeError("Partial simulator read env_ids must be a one-dimensional integer tensor.")
            self._row_mask.fill_(False)
            self._row_mask[env_ids.to(device=self._row_mask.device, dtype=torch.int64)] = True
        self._row_mask &= self._generations != self._cache.generations
        if not self._row_mask.any():
            return
        ids = None if self._row_mask.all() else self._row_mask.nonzero().flatten()
        self._program.execute(ids)
        self._generations[self._row_mask] = self._cache.generations[self._row_mask]


class InvalidatingWriteProgram(WriteProgram):
    """Invalidate even on failure: native writes may have partially applied."""

    def __init__(self, program: WriteProgram, cache: EffectiveParameterCache) -> None:
        self._program = program
        self._cache = cache

    def buffer(self, name: str) -> torch.Tensor:
        return self._program.buffer(name)

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        try:
            self._program.execute(env_ids)
        finally:
            self._cache.invalidate(env_ids)


class CombinedReadProgram(ReadProgram):
    """Serve live state and cached parameters through one stable read surface."""

    def __init__(self, keys: tuple[str, ...], state: ReadProgram, parameters: ReadProgram) -> None:
        self._keys = keys
        self._state = state
        self._parameters = parameters
        self._owners = {key: program for program in (state, parameters) for key in program.keys}

    @property
    def arena_bytes(self) -> int:
        return self._state.arena_bytes + self._parameters.arena_bytes

    @property
    def keys(self) -> tuple[str, ...]:
        return self._keys

    def query(self, key: str) -> SimDataQuery:
        return self._owners[key].query(key)

    def view(self, key: str) -> torch.Tensor:
        return self._owners[key].view(key)

    def execute(self, env_ids: torch.Tensor | None = None) -> None:
        self._state.execute(env_ids)
        self._parameters.execute(env_ids)
