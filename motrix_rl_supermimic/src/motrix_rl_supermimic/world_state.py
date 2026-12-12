# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Task-owned flat state capture and per-term dynamics representations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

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


class StateRepresentation(ABC):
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

    size: int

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
    def features(self, state: torch.Tensor) -> torch.Tensor:
        """Encode one flat state slice as world-model input features."""
        raise NotImplementedError

    @abstractmethod
    def integrate(
        self, state: torch.Tensor, prediction: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        """Apply predicted delta to one flat state slice."""
        raise NotImplementedError

    @abstractmethod
    def delta(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        """Encode the relative change between flat state slices."""
        raise NotImplementedError

    @abstractmethod
    def targets(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        """Return the predictor target for two flat state slices."""
        raise NotImplementedError

    def statistics(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> StateStatistics:
        return StateStatistics(
            self.features(state),
            self.targets(state, next_state, structured=structured, dt=dt),
            self.delta(state, next_state),
        )

    @abstractmethod
    def error(self, pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        """Return prediction-space residuals between flat state slices."""
        raise NotImplementedError

    @abstractmethod
    def error_floor(self, device: str | torch.device) -> torch.Tensor:
        """Return a strictly positive per-dimension loss-normalization floor.

        Prevents near-zero increment variance from amplifying the loss on
        barely-moving dimensions. Width matches :meth:`error` output.
        """
        raise NotImplementedError

    def views(self, state: torch.Tensor) -> Mapping[SimDataQuery, torch.Tensor]:
        """Present one flat state slice as simulator views for imagination.

        The default empty mapping serves tasks whose terms read the canonical
        snapshot (``ReferenceView.physical_state``); tasks whose numerical
        terms declare simulator query inputs override this with an explicit reverse
        binding. It is independent of capture and never inferred from it.
        Query keys are fixed declarations owned by the representation,
        created at construction rather than during numerical evaluation.
        """
        return {}


@dataclass(frozen=True)
class EuclideanState(StateRepresentation):
    """Additive dynamics for task state with no robot-specific geometry."""

    size: int
    error_scale: float = 1.0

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

    State slices address captured tensors; prediction slices may have different
    widths, such as rotation vectors replacing quaternions. All numerical methods
    concatenate only the trailing feature dimension and retain arbitrary batches.

    Terms receive only their own flat tensor slice. Numerical methods return
    tensors; the manager composes those results without shared decoded state.
    """

    def __init__(self, terms: Mapping[str, StateTerm]) -> None:
        if not terms:
            raise ValueError("World-state manager requires at least one term")
        self.terms = dict(terms)
        self._capture_calls: tuple[FunctionCall, ...] | None = None
        self.slices: dict[str, slice] = {}
        self._prediction_slices: dict[str, slice] = {}
        self.size = 0
        self.feature_dim = 0
        self.prediction_dim = 0
        for name, declaration in self.terms.items():
            term = declaration.representation
            if min(term.size, term.feature_dim, term.prediction_dim) <= 0:
                raise ValueError(f"World state term {name!r} requires positive representation widths")
            self.slices[name] = slice(self.size, self.size + term.size)
            self._prediction_slices[name] = slice(self.prediction_dim, self.prediction_dim + term.prediction_dim)
            self.size += term.size
            self.feature_dim += term.feature_dim
            self.prediction_dim += term.prediction_dim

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

    def views(self, state: torch.Tensor) -> Mapping[SimDataQuery, torch.Tensor]:
        """Merge explicit per-representation reverse bindings of one flat state.

        Each term owns a disjoint set of sim keys; a duplicate key means two
        terms claim the same view over different state slices, which capture
        never produced — reject it instead of letting the later term win.
        """
        merged: dict[SimDataQuery, torch.Tensor] = {}
        for name, term in self.terms.items():
            for key, view in term.representation.views(state[..., self.slices[name]]).items():
                if key in merged:
                    raise ValueError(f"World-state terms declare duplicate sim view {key!r}.")
                merged[key] = view
        return merged

    def features(self, state: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [term.representation.features(state[..., self.slices[name]]) for name, term in self.terms.items()], -1
        )

    def integrate(
        self, state: torch.Tensor, prediction: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.integrate(
                    state[..., self.slices[name]], prediction[..., part], structured=structured, dt=dt
                )
                for (name, term), part in zip(self.terms.items(), self._prediction_slices.values())
            ],
            -1,
        )

    def statistics(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> StateStatistics:
        samples = [
            term.representation.statistics(
                state[..., self.slices[name]], next_state[..., self.slices[name]], structured=structured, dt=dt
            )
            for name, term in self.terms.items()
        ]
        return StateStatistics(
            torch.cat([sample.features for sample in samples], -1),
            torch.cat([sample.targets for sample in samples], -1),
            torch.cat([sample.delta for sample in samples], -1),
        )

    def delta(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.delta(state[..., self.slices[name]], next_state[..., self.slices[name]])
                for name, term in self.terms.items()
            ],
            -1,
        )

    def targets(
        self, state: torch.Tensor, next_state: torch.Tensor, *, structured: bool = False, dt: float = 0.02
    ) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.targets(
                    state[..., self.slices[name]], next_state[..., self.slices[name]], structured=structured, dt=dt
                )
                for name, term in self.terms.items()
            ],
            -1,
        )

    def error(self, pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [
                term.representation.error(pred[..., self.slices[name]], truth[..., self.slices[name]])
                for name, term in self.terms.items()
            ],
            -1,
        )

    def error_floor(self, device: str | torch.device) -> torch.Tensor:
        return torch.cat([term.representation.error_floor(device) for term in self.terms.values()], -1)
