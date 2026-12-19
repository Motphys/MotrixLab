# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Logical context contract and runtime/build contexts for manager MDP functions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

import motrix_env_core.manager.actions as action_types
import motrix_env_core.manager.commands as command_types
from motrix_env_core.manager.kernel_data.data import is_kernel_data, iter_leaves, leaf_value_type
from motrix_env_core.manager.metrics import _field_metric
from motrix_env_core.manager.random import RandomSource
from motrix_env_core.manager.shared import SharedData

if TYPE_CHECKING:
    from motrix_env_core.base import EnvCfg
    from motrix_env_core.sim import SimModel


@dataclass(slots=True)
class ManagerContext:
    """Framework-owned manager data available to every compiled term.

    Full-batch terms receive this host instance directly: attribute access, ``dict``
    string lookups, and term-state methods trace under Dynamo with guards on
    object identity. Every entry is the live host object — the actual
    ``CommandTerm``/``ActionTerm`` dataclass instances and writable torch views over the
    per-environment metrics arrays — so kernels and host lifecycle observe one
    state. The class is deliberately not frozen: terms write flags with
    augmented assignment (``ctx.sim_reset_requested |= mask``), whose in-place
    tensor ``__ior__`` rebinds the attribute slot to the same tensor.
    """

    env_id: torch.Tensor
    actions: Mapping[str, action_types.ActionTerm]
    commands: Mapping[str, command_types.CommandTerm]
    metrics: Mapping[str, torch.Tensor]
    dt: float
    # Writable per-lane flag: a command term sets it inside a fused kernel to
    # request simulator-state rematerialization for that lane after the
    # transition. It is not an episode reset: episode bookkeeping and
    # action-term state are untouched (see CommandTerm.advance).
    sim_reset_requested: torch.Tensor
    # Termination union of the transition being evaluated. The evaluate
    # kernel writes it before reward terms run, so reward terms read the
    # current transition. During ordinary step(), command ``update`` hooks
    # run before termination evaluation and see the buffer cleared to False
    # by the step lifecycle, not the previous transition's union.
    # Reset hooks run after the full evaluate and read the final value,
    # backing episode-boundary statistics.
    terminated: torch.Tensor
    # Independent timeout union, published alongside terminated before rewards.
    truncated: torch.Tensor
    # Completed steps before evaluation; ArrayEnv increments after the transition.
    episode_steps: torch.Tensor
    max_episode_steps: int  # Zero disables the standard time_out term.
    # Stateless capability, not tensor kernel data. All consumers on a device
    # share Torch's default stream; separate contexts do not imply RNG isolation.
    rand: RandomSource
    # Read-only mirror of the latest transition's weighted reward total,
    # sharing storage with ``state.reward`` (one tensor from state assembly).
    # The evaluate kernel writes it before the command ``advance`` hooks run,
    # so a hook observes the current step's reward — per-step curriculum
    # accumulators (return-based start sampling) fold it in place.
    reward: torch.Tensor
    shared: Mapping[str, torch.Tensor | SharedData] = field(default_factory=dict, kw_only=True)

    def __post_init__(self) -> None:
        """Establish the kernel leaf-type contract for every constructed context."""
        for leaf_path, annotation, leaf_value in iter_leaves(self):
            value_type = leaf_value_type(annotation)
            if value_type is None:
                raise TypeError(
                    f"manager_context KernelData {'.'.join(leaf_path)} "
                    "expected a tensor, an ndarray, or a numeric scalar."
                )
            if value_type in (np.ndarray, torch.Tensor):
                if not isinstance(leaf_value, value_type):
                    raise TypeError(f"manager_context field {'.'.join(leaf_path)!r} must be {value_type.__name__}.")
            elif type(leaf_value) is not value_type:
                raise TypeError(
                    f"manager_context field {'.'.join(leaf_path)!r} must return "
                    f"{value_type.__name__}, got {type(leaf_value).__name__}."
                )

    def _can_slice_observation_rows(self) -> bool:
        """Return whether every command and shared entry can be row-sliced without guessing shapes."""
        num_envs = self.env_id.numel()

        def has_ambiguous_leaf(value: object) -> bool:
            if isinstance(value, (torch.Tensor, np.ndarray)):
                return value.ndim > 0 and value.shape[0] == num_envs
            if isinstance(value, Mapping):
                return any(has_ambiguous_leaf(child) for child in value.values())
            if is_kernel_data(value):
                return any(has_ambiguous_leaf(leaf) for _, _, leaf in iter_leaves(value))
            return False

        for cmd in self.commands.values():
            if type(cmd).slice_rows is not command_types.CommandTerm.slice_rows:
                continue
            for item in fields(cmd):
                if item.name in ("command", "sim") or _field_metric(item) is not None:
                    continue
                if has_ambiguous_leaf(getattr(cmd, item.name)):
                    return False

        for item in self.shared.values():
            if isinstance(item, SharedData):
                if type(item).slice_rows is not SharedData.slice_rows:
                    continue
                if has_ambiguous_leaf(item):
                    return False
            elif has_ambiguous_leaf(item):
                return False

        return True

    def _observation_rows(self, env_ids: torch.Tensor) -> ManagerContext:
        """Gather read-only observation inputs in the requested environment order."""
        num_envs = self.env_id.numel()
        return replace(
            self,
            env_id=env_ids,
            actions={
                name: action_types.ActionState(action_queue=state.action_queue[env_ids], action_ptr=state.action_ptr)
                for name, state in self.actions.items()
            },
            commands={name: cmd.slice_rows(env_ids) for name, cmd in self.commands.items()},
            metrics={
                name: v[env_ids] if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == num_envs else v
                for name, v in self.metrics.items()
            },
            sim_reset_requested=self.sim_reset_requested[env_ids],
            terminated=self.terminated[env_ids],
            reward=self.reward[env_ids],
            shared={
                name: item.slice_rows(env_ids) if isinstance(item, SharedData) else item
                for name, item in self.shared.items()
            },
        )


@dataclass(frozen=True, slots=True)
class BuildContext:
    """Explicit construction inputs and independently owned terms, without an environment.

    ManagerEnv constructs terms in this order: shared data, commands, command metric
    materialization/validation, actions, events, rewards, metrics, terminations, then
    observations. All event factories, including reset events, see the complete
    action and command mappings.

    Availability during each factory call:

    * Shared data: all mappings are empty. All later factories see the complete
      shared mapping; no factory may replace its entries or their tensor storage.
    * Command: ``actions`` and ``commands`` are empty. Command factories must
      be independent; runtime hooks receive the complete command mapping later.
    * Action: ``actions`` is empty and ``commands`` is complete. Configs declare
      simulator inputs before model compilation; factories construct runtimes
      afterward. Actions are published only after every runtime is bound.
    * Event, reward, metric, termination, and observation: both collections are complete.

    Treat dependencies as read-only. These mappings are not a lazy resolver:
    missing entries are not constructed on access. A factory must not retain
    an early mapping expecting it to become the final action collection.
    Contexts constructed outside ManagerEnv must receive their dependencies
    explicitly; this ordering only describes ManagerEnv's construction flow.

    ``num_envs`` is the row count of the instance being constructed, not the
    batch size of a later rollout. ``seed`` initializes that owner's
    construction/reset generators; numerical terms access the process-default
    Torch RNG through the explicit ``ManagerContext.rand`` capability.
    Tensor factories follow Torch's default device unless a dependency requires
    an explicit device; device selection belongs to the assembly caller.
    """

    cfg: EnvCfg
    actions: Mapping[str, action_types.ActionTerm]
    commands: Mapping[str, command_types.CommandTerm]
    # Compiled scene model when one exists; model-free task builds construct
    # terms without it.
    model: SimModel | None = None
    num_envs: int = field(kw_only=True)
    seed: int = field(kw_only=True)
    shared: Mapping[str, torch.Tensor | SharedData] = field(default_factory=dict, kw_only=True)


__all__ = ["BuildContext", "ManagerContext"]
