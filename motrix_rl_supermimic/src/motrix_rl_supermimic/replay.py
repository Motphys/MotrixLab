# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0
# Adapted from SuperMimic (supermimic_vibed), Copyright (c) 2026 ETH Zurich,
# Chong Zhang. MIT License.

"""Fixed-size replay of simulator transitions laid out as (time, env).

State/context widths come from their assembled terms and actions from the task space; scalar bookkeeping
(frame index, episode step, done) is part of the provider contract.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import torch

from motrix_rl.transport.schema import TransitionField, TransitionSchema
from motrix_rl_supermimic.perception import PerceptionCfg
from motrix_rl_supermimic.transitions import Transitions

__all__ = ["ReplayBuffer", "transition_schema"]


def transition_schema(
    *, state_dim: int, context_dim: int, action_dim: int, perception: PerceptionCfg | None = None
) -> TransitionSchema:
    """Replay and transport fields derived from the assembled task dimensions."""
    sensor_fields = []
    if perception is not None:
        for field in perception.storage_fields:
            if field.name in {"policy", "value", "goal", "mask", "index"}:
                raise ValueError(f"Reserved perception field name {field.name!r}")
            sensor_fields.extend((field, replace(field, name="next_" + field.name)))
    return TransitionSchema(
        (
            TransitionField("s", (state_dim,), torch.float32),
            TransitionField("s1", (state_dim,), torch.float32),
            TransitionField("a", (action_dim,), torch.float32),
            TransitionField("a_prev", (action_dim,), torch.float32),
            TransitionField("xi", (context_dim,), torch.float32),
            TransitionField("r", (), torch.float32),
            TransitionField("f", (), torch.long),
            TransitionField("ep_step", (), torch.int32),
            TransitionField("done", (), torch.bool),
            *sensor_fields,
        )
    )


class ReplayNotReady(RuntimeError):
    """Sparse replay temporarily has no complete imagination history."""


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        device: str | torch.device = "cpu",
        *,
        state_dim: int,
        context_dim: int,
        action_dim: int,
        perception: PerceptionCfg | None = None,
    ) -> None:
        if T <= 0 or N <= 0:
            raise ValueError("Replay capacity and environment count must be positive")
        self.T, self.N, self.device = T, N, device
        self.data: dict[str, torch.Tensor] = {}
        schema = transition_schema(
            state_dim=state_dim, context_dim=context_dim, action_dim=action_dim, perception=perception
        )
        for field in schema.fields:
            self.data[field.name] = torch.zeros((T,) + schema.slot_shape(field, N), dtype=field.dtype, device=device)
        self.sensor_fields = () if perception is None else tuple(f.name for f in perception.storage_fields)
        self.perception_fields = tuple(key for name in self.sensor_fields for key in (name, "next_" + name))
        self.inference_fields = () if perception is None else perception.inference_fields
        self.ptr, self.size = 0, 0
        self.occupied = torch.zeros((T, N), dtype=torch.bool, device=device)
        # Counts come from compact batch shapes, never device reductions. Even
        # empty collector steps consume one time row and evict its old samples.
        self._row_counts = [0] * T
        self.num_samples = 0

    def window_start_count(self, k: int) -> int:
        """Number of occupied starts with room for a k-step time window."""
        if k <= 0:
            raise ValueError("Window length must be positive")
        if k > self.size:
            return 0
        return self.num_samples - sum(self._row_counts[(self.ptr - offset) % self.T] for offset in range(1, k))

    @torch.no_grad()
    def add(self, transitions: Transitions, *, env_ids: torch.Tensor | None = None) -> None:
        """Store one real time step, containing only collector-approved rows.

        ``env_ids`` maps compact K-row tensors to original environment slots;
        ``None`` means all N environments. An empty batch still advances time.
        """
        count = self.N if env_ids is None else env_ids.numel()
        self.num_samples += count - self._row_counts[self.ptr]
        self._row_counts[self.ptr] = count
        self.occupied[self.ptr].zero_()
        if count != self.N:
            for storage in self.data.values():
                storage[self.ptr].zero_()
        if count:
            values = transitions.to_dict()
            for name, storage in self.data.items():
                if env_ids is None:
                    storage[self.ptr].copy_(values[name])
                else:
                    storage[self.ptr, env_ids] = values[name]
            if env_ids is None:
                self.occupied[self.ptr].fill_(True)
            else:
                self.occupied[self.ptr, env_ids] = True
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time index (0 = oldest) to the storage row."""
        return (self.ptr - self.size + age) % self.T

    def sample_windows(self, B: int, k: int, *, initial_perception_only: bool = False) -> dict[str, torch.Tensor]:
        """Sample ``k``-step windows with ``(B, k, ...)`` dynamics tensors.

        With ``initial_perception_only=True``, sensor inputs are returned only for
        the window's initial frame as ``(B, 1, ...)``; successor sensors always
        retain their full ``(B, k, ...)`` shape.
        """
        if B <= 0 or k <= 0 or k > self.size:
            raise ValueError("Need B > 0 and 1 <= k <= the stored replay size")
        count = self.window_start_count(k)
        if count == 0:
            raise RuntimeError("Replay has no occupied starts with room for the requested window")
        if count == (self.size - k + 1) * self.N:
            t0 = torch.randint(0, self.size - k + 1, (B,), device=self.device)
            env = torch.randint(0, self.N, (B,), device=self.device)
        else:
            # Sparse collector failures are exceptional; nonzero may synchronize
            # here, while the ordinary dense path retains its two randint calls.
            ages = torch.arange(self.size - k + 1, device=self.device)
            eligible = self.occupied[self._row(ages)].nonzero()
            selected = eligible[torch.randint(0, count, (B,), device=self.device)]
            t0, env = selected.unbind(-1)
        ages = t0.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        e = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, e] for key in ("s", "s1", "a", "xi", "done")}
        starts = rows[:, :1] if initial_perception_only else rows
        for key in self.sensor_fields:
            out[key] = self.data[key][starts, env[:, None]]
            out["next_" + key] = self.data["next_" + key][rows, e]
        # Ordinary episode endings retain their own target. A missing transition
        # cuts the entire remaining suffix, even if later slots are occupied.
        d = out["done"].float()
        past_done = torch.cumprod(torch.cat((torch.ones(B, 1, device=self.device), 1 - d[:, :-1]), -1), -1)
        mask = past_done * self.occupied[rows, e].float().cumprod(-1)
        valid = mask.bool().unsqueeze(-1)
        initial = out["s"][:, :1]
        # Safe suffix values must be installed before task mirroring or other
        # numerical consumers, not merely multiplied by a zero loss mask.
        out["s1"] = torch.where(valid, out["s1"], initial)
        out["s"] = torch.where(valid, out["s"], initial)
        out["a"] = torch.where(valid, out["a"], 0.0)
        out["xi"] = torch.where(valid, out["xi"], 0.0)
        for key in self.sensor_fields:
            field_mask = mask.bool().reshape(*mask.shape, *((1,) * (out[key].ndim - 2)))
            out["next_" + key] = torch.where(field_mask, out["next_" + key], out[key][:, :1])
            if not initial_perception_only:
                out[key] = torch.where(field_mask, out[key], out[key][:, :1])
        out["mask"] = mask
        return out

    def _complete_history(self, age: torch.Tensor, env: torch.Tensor, hist: int) -> torch.Tensor:
        rows = self._row(age)
        steps = self.data["ep_step"][rows, env].long()
        required = steps.clamp(max=hist - 1)
        valid = (age >= required) & self.occupied[rows, env]
        for offset in range(1, hist):
            previous = self._row((age - offset).clamp(min=0))
            continuous = (
                self.occupied[previous, env]
                & (self.data["ep_step"][previous, env] == steps - offset)
                & ~self.data["done"][previous, env]
            )
            valid &= (required < offset) | continuous
        return valid

    def sample_starts(
        self,
        B: int,
        hist: int,
        *,
        valid_frames: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Select valid starts before gathering their oldest-first observation histories.

        ``valid_frames`` restricts candidate reference frames to those supporting
        the task's imagination horizon. History continuity and this predicate
        must both hold; sampling with replacement returns exactly ``B`` starts.
        """
        if B <= 0 or hist <= 0 or self.size == 0:
            raise ValueError("Need a nonempty replay and positive batch/history sizes")
        if self.num_samples == 0:
            raise ReplayNotReady("Replay has no occupied imagination starts")
        selected_ages, selected_envs = [], []
        count = 0
        # Keep retry kernels full-sized rather than producing small GPU tail
        # batches. This is the only rejection loop, so a predicate uses 2B, not 4B.
        candidates = B if valid_frames is None else 2 * B
        occupied = None
        if self.num_samples != self.size * self.N:
            ages = torch.arange(self.size, device=self.device)
            occupied = self.occupied[self._row(ages)].nonzero()
            # Sparse occupancy is already materialized here. Check its history
            # candidates once, not 100 futile random draws when all are broken.
            complete = self._complete_history(occupied[:, 0], occupied[:, 1], hist)
            if not bool(complete.any()):
                raise ReplayNotReady("Sparse replay has no complete observation history prefix")
        for _ in range(100):
            if occupied is None:
                age = torch.randint(0, self.size, (candidates,), device=self.device)
                env = torch.randint(0, self.N, (candidates,), device=self.device)
            else:
                selected = occupied[torch.randint(0, self.num_samples, (candidates,), device=self.device)]
                age, env = selected.unbind(-1)
            valid = self._complete_history(age, env, hist)
            if valid_frames is not None:
                valid &= valid_frames(self.data["f"][self._row(age), env])
            ids = valid.nonzero().flatten()[: B - count]
            selected_ages.append(age[ids])
            selected_envs.append(env[ids])
            count += ids.numel()
            if count == B:
                break
        if count != B:
            raise RuntimeError(
                f"Replay found {count}/{B} valid imagination starts after 100 attempts; "
                "require a complete observation history prefix and valid future frames"
            )
        age, env = torch.cat(selected_ages), torch.cat(selected_envs)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        positions = torch.arange(hist, device=self.device)[None].expand(B, -1)
        index = torch.maximum(positions, (hist - 1 - ep_step).clamp(min=0)[:, None])
        back = hist - 1 - index
        hrows = self._row(age.unsqueeze(-1) - back)
        henv = env.unsqueeze(-1).expand_as(hrows)
        keys = ("s", "a_prev", "xi", "f")
        start = {k: self.data[k][row, env] for k in (*keys, *self.inference_fields)}
        hist_d = {k: self.data[k][hrows, henv] for k in keys}
        hist_d["index"] = index
        return start, hist_d
