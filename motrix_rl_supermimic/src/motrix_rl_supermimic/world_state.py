# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Task-owned flat state capture and per-term dynamics representations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any, Generic, NamedTuple, TypeVar

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager.parameter_tree import iter_parameter_leaves
from motrix_env_core.manager.resolver import FunctionCall, ManagerTermResolver
from motrix_env_core.manager.terms import BaseTerm
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery


class StateStatistics(NamedTuple):
    """World-model normalization samples for one observed transition."""

    features: torch.Tensor
    targets: torch.Tensor
    delta: torch.Tensor


StateT = TypeVar("StateT")
# Each term has its own concrete StateT. Only this heterogeneous boundary erases it.
WorldState = dict[str, Any]


def _map_leaves(fn: Callable[..., torch.Tensor], first: Any, *others: Any) -> Any:
    """Map matching tensor leaves of a tensor or a nested state dataclass."""
    if isinstance(first, torch.Tensor):
        return fn(first, *others)
    return type(first)(
        **{
            f.name: _map_leaves(fn, getattr(first, f.name), *(getattr(other, f.name) for other in others))
            for f in fields(first)
        }
    )


def map_state(fn: Callable[..., torch.Tensor], first: WorldState, *others: WorldState) -> WorldState:
    return {name: _map_leaves(fn, value, *(other[name] for other in others)) for name, value in first.items()}


def stack_states(states: Sequence[WorldState], *, dim: int) -> WorldState:
    return map_state(lambda *xs: torch.stack(xs, dim), *states)


def select_active(active: torch.Tensor, state: WorldState, initial: WorldState) -> WorldState:
    """Reset masked training lanes, broadcasting over each leaf's own trailing axes."""

    def select(x: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        return torch.where(active.reshape(-1, *([1] * (x.ndim - 1))), x, x0)

    return map_state(select, state, initial)


class StateRepresentation(ABC, Generic[StateT]):
    """Pure numerical representation of one named state slice.

    Methods define the slice's dynamics encoding while preserving arbitrary
    leading batch dimensions. Capture dependencies belong to :class:`StateTerm`.

    Three widths describe one term and may differ: ``size`` is the term's
    width inside a captured state tensor, ``feature_dim`` the width of its
    world-model input encoding, and ``prediction_dim`` the width of its
    predicted delta (for example rotation vectors instead of quaternions).
    ``delta``, ``targets`` output, and ``error_floor`` share one width so
    the world-model loss can normalize residuals by running statistics clamped
    to the floor.
    """

    needs_output_norm = True
    initial_bias = 0.0

    def loss(
        self, predicted: StateT, target: StateT, output: torch.Tensor, scale: torch.Tensor, regression_width: int
    ) -> torch.Tensor:
        """Contribution to mean squared error over all continuous coordinates."""
        return (self.error(predicted, target) / scale).square().sum(-1) / regression_width

    size: int

    @property
    def regression_width(self) -> int:
        """Coordinates contributing to the shared continuous-error mean."""
        return self.prediction_dim

    @property
    @abstractmethod
    def feature_dim(self) -> int:
        """Width of the decoded state features fed to the world model."""
        raise NotImplementedError

    @property
    @abstractmethod
    def prediction_dim(self) -> int:
        """Width of one predicted increment; may differ from ``size``."""
        raise NotImplementedError

    @abstractmethod
    def unpack(self, flat: torch.Tensor) -> StateT:
        """Decode replay rows into a tensor or a dataclass of batched tensors."""
        raise NotImplementedError

    @abstractmethod
    def pack(self, state: StateT) -> torch.Tensor:
        """Encode a state at a flat storage or external inference boundary."""
        raise NotImplementedError

    @abstractmethod
    def features(self, state: StateT) -> torch.Tensor:
        """Encode one decoded state slice as world-model input features."""
        raise NotImplementedError

    @abstractmethod
    def integrate(
        self, state: StateT, prediction: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> StateT:
        """Apply predicted delta to one decoded state slice."""
        raise NotImplementedError

    def advance(
        self,
        state: StateT,
        prediction: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        *,
        structured: bool = False,
        dt: float = 0.02,
    ) -> StateT:
        """Advance one decoded state slice with access to the step action and context.

        Learned representations override :meth:`integrate`; deterministic state slices
        with ``prediction_dim == 0`` override :meth:`advance` directly.
        """
        del action, context
        return self.integrate(state, prediction, structured=structured, dt=dt)

    @abstractmethod
    def delta(self, state: StateT, next_state: StateT) -> torch.Tensor:
        """Encode the relative change between decoded state slices."""
        raise NotImplementedError

    @abstractmethod
    def targets(self, state: StateT, next_state: StateT, *, structured: bool = False, dt: float = 0.02) -> torch.Tensor:
        """Return the predictor target for two decoded state slices."""
        raise NotImplementedError

    def statistics(
        self, state: StateT, next_state: StateT, *, structured: bool = False, dt: float = 0.02
    ) -> StateStatistics:
        return StateStatistics(
            self.features(state),
            self.targets(state, next_state, structured=structured, dt=dt),
            self.delta(state, next_state),
        )

    @abstractmethod
    def error(self, pred: StateT, truth: StateT) -> torch.Tensor:
        """Return prediction-space residuals between decoded state slices."""
        raise NotImplementedError

    @abstractmethod
    def error_floor(self, device: str | torch.device) -> torch.Tensor:
        """Return a strictly positive per-dimension loss-normalization floor.

        Prevents near-zero increment variance from amplifying the loss on
        barely-moving dimensions. Width matches :meth:`error` output.
        """
        raise NotImplementedError

    def views(self, state: StateT) -> Mapping[SimDataQuery, torch.Tensor]:
        """Present one decoded state slice as simulator views for imagination.

        Task representations explicitly declare reverse bindings independent of capture.
        """
        return {}


@dataclass(frozen=True)
class EuclideanState(StateRepresentation[torch.Tensor]):
    """Additive dynamics for task state with no robot-specific geometry."""

    size: int
    error_scale: float = 1.0

    def unpack(self, flat: torch.Tensor) -> torch.Tensor:
        return flat

    def pack(self, state: torch.Tensor) -> torch.Tensor:
        return state

    @property
    def feature_dim(self) -> int:
        return self.size

    @property
    def prediction_dim(self) -> int:
        return self.size

    def features(self, state: torch.Tensor) -> torch.Tensor:
        return state

    def integrate(
        self, state: torch.Tensor, prediction: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        return state + prediction

    def delta(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        return next_state - state

    def targets(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        return self.delta(state, next_state)

    def statistics(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> StateStatistics:
        delta = self.delta(state, next_state)
        return StateStatistics(self.features(state), delta, delta)

    def error(self, pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        return pred - truth

    def error_floor(self, device: str | torch.device) -> torch.Tensor:
        return torch.full((self.size,), self.error_scale, device=device)


@dataclass(frozen=True)
class BernoulliState(EuclideanState):
    """Binary supervision predicted from the other state terms, never fed back as input."""

    loss_weight: float = 1.0
    initial_logit: float = 0.0

    needs_output_norm = False
    regression_width = 0

    @property
    def initial_bias(self) -> float:
        return self.initial_logit

    def loss(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        output: torch.Tensor,
        scale: torch.Tensor,
        regression_width: int,
    ) -> torch.Tensor:
        return self.loss_weight * torch.nn.functional.binary_cross_entropy_with_logits(
            output, target, reduction="none"
        ).sum(-1)

    @property
    def feature_dim(self) -> int:
        return 0

    def features(self, state: torch.Tensor) -> torch.Tensor:
        return state[..., :0]

    def integrate(
        self, state: torch.Tensor, prediction: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        return prediction.sigmoid()


@dataclass(frozen=True)
class DeterministicState(StateRepresentation[torch.Tensor], ABC):
    """State slice fed to the world model and updated analytically from action and context.

    Occupies zero world-model prediction dimensions and contributes no dynamics loss.
    Subclasses implement :meth:`advance` to compute the next slice deterministically.
    """

    size: int

    needs_output_norm = False
    regression_width = 0

    def unpack(self, flat: torch.Tensor) -> torch.Tensor:
        return flat

    def pack(self, state: torch.Tensor) -> torch.Tensor:
        return state

    @property
    def feature_dim(self) -> int:
        return self.size

    @property
    def prediction_dim(self) -> int:
        return 0

    def features(self, state: torch.Tensor) -> torch.Tensor:
        return state

    def integrate(
        self, state: torch.Tensor, prediction: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        del prediction, structured, dt
        raise NotImplementedError("DeterministicState requires advance(state, prediction, action, context)")

    @abstractmethod
    def advance(
        self,
        state: torch.Tensor,
        prediction: torch.Tensor,
        action: torch.Tensor,
        context: torch.Tensor,
        *,
        structured: bool = False,
        dt: float = 0.02,
    ) -> torch.Tensor:
        raise NotImplementedError

    def delta(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        del next_state
        return state[..., :0]

    def targets(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        del next_state, structured, dt
        return state[..., :0]

    def error(self, pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        del truth
        return pred[..., :0]

    def error_floor(self, device: str | torch.device) -> torch.Tensor:
        return torch.empty((0,), device=device)


class StateTerm(BaseTerm):
    """Pure capture function, explicit input declarations, and a representation.

    Capture receives only the resolved positional/keyword values, without a manager
    context, and returns its complete flat state slice as a Tensor. Simulator query
    declarations resolve against each invocation's explicit read mapping.
    """

    def __init__(
        self,
        func: Callable[..., torch.Tensor],
        *args: Any,
        representation: StateRepresentation,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(func, *args, kwargs=kwargs)
        self.representation = representation


@configclass
class StateTermCfg(ABC):
    @abstractmethod
    def __call__(self, ctx: BuildContext) -> StateTerm:
        raise NotImplementedError


class WorldStateManager:
    """Ordered state capture whose terms own their numerical representations.

    Capture and replay use flat storage. Recurrence uses a fixed mapping of
    decoded terms; only features and prediction-space outputs concatenate.
    """

    def __init__(self, terms: Mapping[str, StateTerm]) -> None:
        if not terms:
            raise ValueError("World-state manager requires at least one term")
        self.terms = dict(terms)
        self._capture_calls: tuple[FunctionCall, ...] | None = None
        self.slices: dict[str, slice] = {}
        self.prediction_slices: dict[str, slice] = {}
        self.size = 0
        self.feature_dim = 0
        self.prediction_dim = 0
        for name, declaration in self.terms.items():
            term = declaration.representation
            if term.size <= 0 or term.prediction_dim < 0 or term.feature_dim < 0:
                raise ValueError(f"World state term {name!r} requires valid representation widths")
            self.slices[name] = slice(self.size, self.size + term.size)
            self.prediction_slices[name] = slice(self.prediction_dim, self.prediction_dim + term.prediction_dim)
            self.size += term.size
            self.feature_dim += term.feature_dim
            self.prediction_dim += term.prediction_dim

        if self.prediction_dim <= 0:
            raise ValueError("World-state manager requires at least one predicted term")

        self.regression_width = sum(term.representation.regression_width for term in self.terms.values())

    def loss(self, states: WorldState, targets: WorldState, outputs: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        losses = []
        for name, term in self.terms.items():
            if term.representation.prediction_dim == 0:
                continue
            part = self.prediction_slices[name]
            losses.append(
                term.representation.loss(
                    states[name], targets[name], outputs[..., part], scale[part], self.regression_width
                )
            )
        return sum(losses)

    def resolve_capture(self, resolver: ManagerTermResolver) -> None:
        """Prepare capture calls without retaining live simulator maps or query tensors."""
        calls = []
        for name, term in self.terms.items():
            # State factories run after model compilation, so they cannot introduce
            # model declarations into the compiled model dependency plan.
            for value in (*term.args, term.kwargs):
                for path, leaf in iter_parameter_leaves(value, path=f"world_state.{name}"):
                    if isinstance(leaf, SimModelDeclaration):
                        raise TypeError(f"World state capture {path}: model declarations are not supported.")
            calls.append(
                resolver.resolve_function(term.dispatch, term.args, term.kwargs, context=f"World state capture {name}")
            )
        self._capture_calls = tuple(calls)

    def capture(self, out: torch.Tensor, *, sim_states: Mapping[str, torch.Tensor]) -> None:
        """Resolve this invocation's inputs and copy returned Tensors into state slices."""
        if self._capture_calls is None:
            raise RuntimeError("World state capture calls must be resolved before capture.")
        for name, call in zip(self.terms, self._capture_calls):
            value = call.invoke(sim_states=sim_states)
            target = out[..., self.slices[name]]
            if value.shape != target.shape:
                raise ValueError(
                    f"World state capture {name!r} returned shape {tuple(value.shape)}, expected {tuple(target.shape)}."
                )
            target.copy_(value)

    def unpack(self, flat: torch.Tensor) -> WorldState:
        return {name: term.representation.unpack(flat[..., self.slices[name]]) for name, term in self.terms.items()}

    def pack(self, state: WorldState) -> torch.Tensor:
        return torch.cat([term.representation.pack(state[name]) for name, term in self.terms.items()], -1)

    def views(self, state: WorldState) -> Mapping[SimDataQuery, torch.Tensor]:
        """Merge explicit per-representation reverse bindings of one decoded state.

        Each term owns a disjoint set of sim keys; a duplicate key means two
        terms claim the same view over different state slices, which capture
        never produced — reject it instead of letting the later term win.
        """
        merged: dict[SimDataQuery, torch.Tensor] = {}
        for name, term in self.terms.items():
            for key, view in term.representation.views(state[name]).items():
                if key in merged:
                    raise ValueError(f"World-state terms declare duplicate sim view {key!r}.")
                merged[key] = view
        return merged

    def features(self, state: WorldState) -> torch.Tensor:
        return torch.cat([term.representation.features(state[name]) for name, term in self.terms.items()], -1)

    def integrate(
        self,
        state: WorldState,
        prediction: torch.Tensor,
        *,
        action: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        structured: bool = False,
        dt: float = 0.02,
    ) -> WorldState:
        if action is not None and context is not None:
            return {
                name: term.representation.advance(
                    state[name],
                    prediction[..., self.prediction_slices[name]],
                    action,
                    context,
                    structured=structured,
                    dt=dt,
                )
                for name, term in self.terms.items()
            }
        return {
            name: term.representation.integrate(
                state[name], prediction[..., self.prediction_slices[name]], structured=structured, dt=dt
            )
            for name, term in self.terms.items()
        }

    def statistics(
        self, state: WorldState, next_state: WorldState, *, structured: bool = False, dt: float = 0.02
    ) -> StateStatistics:
        features, targets, deltas = [], [], []
        for name, term in self.terms.items():
            rep = term.representation
            if rep.prediction_dim == 0:
                features.append(rep.features(state[name]))
            else:
                sample = rep.statistics(state[name], next_state[name], structured=structured, dt=dt)
                features.append(sample.features)
                targets.append(sample.targets)
                deltas.append(sample.delta)
        return StateStatistics(
            torch.cat(features, -1),
            torch.cat(targets, -1),
            torch.cat(deltas, -1),
        )

    def delta(self, state: WorldState, next_state: WorldState) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.delta(state[name], next_state[name])
                for name, term in self.terms.items()
                if term.representation.prediction_dim > 0
            ],
            -1,
        )

    def targets(
        self, state: WorldState, next_state: WorldState, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.targets(state[name], next_state[name], structured=structured, dt=dt)
                for name, term in self.terms.items()
                if term.representation.prediction_dim > 0
            ],
            -1,
        )

    def error(self, pred: WorldState, truth: WorldState) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.error(pred[name], truth[name])
                for name, term in self.terms.items()
                if term.representation.prediction_dim > 0
            ],
            -1,
        )

    def error_floor(self, device: str | torch.device) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.error_floor(device)
                for term in self.terms.values()
                if term.representation.prediction_dim > 0
            ],
            -1,
        )
