# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Typed real transitions shared by transport consumers, learner and replay."""

from collections.abc import Mapping
from dataclasses import dataclass, field

import torch

_BASE_FIELDS = {"s", "s1", "a", "a_prev", "xi", "r", "f", "ep_step", "done"}


@dataclass(frozen=True)
class Transitions:
    """Tensor views of transitions, without taking ownership of their storage.

    A collector step has a leading environment dimension; transport spans may
    also have a leading time dimension. Ring views expire when reads are committed.
    Dtypes follow the transition schema and are decoded at the transport boundary.
    """

    state: torch.Tensor
    next_state: torch.Tensor
    action: torch.Tensor
    previous_action: torch.Tensor
    context: torch.Tensor
    reward: torch.Tensor
    frame: torch.Tensor
    episode_step: torch.Tensor
    done: torch.Tensor
    perception: Mapping[str, torch.Tensor] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, values: Mapping[str, torch.Tensor]) -> "Transitions":
        """Wrap schema-named tensors without copying or converting them."""
        return cls(
            state=values["s"],
            next_state=values["s1"],
            action=values["a"],
            previous_action=values["a_prev"],
            context=values["xi"],
            reward=values["r"],
            frame=values["f"],
            episode_step=values["ep_step"],
            done=values["done"],
            perception={k: x for k, x in values.items() if k not in _BASE_FIELDS},
        )

    def to_dict(self) -> dict[str, torch.Tensor]:
        """Expose schema-named tensor views for field-oriented storage."""
        return {
            "s": self.state,
            "s1": self.next_state,
            "a": self.action,
            "a_prev": self.previous_action,
            "xi": self.context,
            "r": self.reward,
            "f": self.frame,
            "ep_step": self.episode_step,
            "done": self.done,
            **self.perception,
        }

    def to(self, device: str | torch.device) -> "Transitions":
        """Move tensors to a device, reusing storage when already on that device."""
        return Transitions.from_dict({k: x.to(device) for k, x in self.to_dict().items()})

    def at_step(self, index: int) -> "Transitions":
        """Select one time step of a batch, retaining the environment dimension."""
        return Transitions.from_dict({k: x[index] for k, x in self.to_dict().items()})
