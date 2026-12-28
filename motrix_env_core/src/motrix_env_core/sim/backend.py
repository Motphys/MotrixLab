# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Backend-neutral simulator boundary consumed by environment frontends.

The :class:`SimBackend` interface owns simulator construction, model metadata,
read-program compilation, and write-program compilation. Runtime simulator
objects and backend-specific types remain behind this boundary; environments
interact with the backend through the shared query and write interfaces.
"""

from __future__ import annotations

import abc
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch

from motrix_env_core.config import SimCfg
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.sim.device import execution_device_context
from motrix_env_core.sim.effective_parameters import (
    CachedParameterReadProgram,
    CombinedReadProgram,
    EffectiveParameterCache,
    InvalidatingWriteProgram,
)
from motrix_env_core.sim.entity_map import SceneEntityMap
from motrix_env_core.sim.model import ModelQuery, SimModel
from motrix_env_core.sim.read import OverrideParameterQuery, ReadProgram, SimDataQuery
from motrix_env_core.sim.write import ParameterOverrideWrite, SimWrite, WriteProgram


@dataclass(frozen=True)
class SimBackendCapabilities:
    """Capabilities exposed by a simulator backend to environment frontends."""

    env_creation: bool = True
    env_creation_unavailable_reason: str = ""


@dataclass(frozen=True)
class RenderConfig:
    """Runtime rendering settings, independent of scene and video encoding.

    Environments derive these settings from their headless/record initialization
    arguments so immutable models configure output before build. Headless rendering provides
    offscreen frames for screenshots or an optional video recorder.
    """

    headless: bool = False
    record: RecordConfig | None = None

    def __post_init__(self) -> None:
        if not self.headless and self.record is not None and self.record.path is not None:
            raise ValueError("video recording requires headless=True")


@dataclass(frozen=True)
class RecordConfig:
    """Capture dimensions and optional video output; no destination means still capture."""

    width: int = 256
    height: int = 256
    path: Path | None = None
    fps: int = 60
    num_frames: int | None = None

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("record width and height must be positive")
        if self.path is not None:
            if self.fps <= 0:
                raise ValueError(f"fps must be positive, got {self.fps}")
            if self.num_frames is None or self.num_frames <= 0:
                raise ValueError("video recording requires positive num_frames")
            if self.width % 2 or self.height % 2:
                raise ValueError("video width and height must be even for yuv420p encoding")


class SimRenderer(abc.ABC):
    """Backend-owned renderer bound to one environment's live state.

    Renderers bind the backend's model and simulator data at creation and pull
    state themselves; the frontend never touches simulator render types. The
    rendering mode is fixed by the :class:`RenderConfig` used at creation:
    interactive renderers present frames through :meth:`render`, headless
    renderers return frames through :meth:`capture`. :meth:`render`
    presents one frame in both modes (windowed viewer input, or an offscreen
    sync when headless). :meth:`capture` returns frames and exists only
    in headless mode: windowed renderers set no system render target, so there
    are no pixels to return.
    """

    @property
    @abc.abstractmethod
    def is_closed(self) -> bool:
        """Whether the viewer was closed or renderer resources were released."""

    @abc.abstractmethod
    def render(self) -> None:
        """Present one frame from the current simulator state (sync + viewer input)."""

    @abc.abstractmethod
    def capture(self) -> torch.Tensor:
        """Return the current system-camera view as an HxWx3 uint8 image tensor (headless only)."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release renderer resources."""


class SimBackend(abc.ABC):
    """One simulator: construction-time scene translation plus live behavior.

    Constructing a backend with ``(scene, sim, num_envs)`` compiles the
    neutral ``SceneCfg`` into the simulator's own model and batched data —
    scene compilation is the backend's internal affair and no compiled
    artifact crosses this boundary. Afterwards the backend serves both
    faces: static translation (:meth:`compile_model`,
    :meth:`compile_reads`, :meth:`compile_writes`) and live
    behavior (:meth:`step`, shape properties).
    """

    name: str
    device_type: ClassVar[str] = "cpu"
    device: torch.device  #: Device of the backend's live state and program storage.
    capabilities: ClassVar[SimBackendCapabilities] = SimBackendCapabilities()

    def __init__(
        self,
        scene: SceneCfg,
        sim: SimCfg,
        num_envs: int,
        *,
        render: RenderConfig | None = None,
        device: torch.device = torch.device("cpu"),
        effective_parameters: EffectiveParameterCache | None = None,
    ) -> None:
        """Compile ``scene`` and allocate ``num_envs`` batched data rows.

        Concrete backends own this contract: they must finish all scene
        translation here so every member below is usable immediately after
        construction. ``num_envs`` fixes the batch width for the backend's
        lifetime. The base retains ``scene`` so :meth:`compile_model` can
        feed the model compiler both of its inputs.
        """
        self._scene = scene
        self.device = device
        self._effective_parameters = effective_parameters
        del sim, render

    def invalidate_effective_parameters(self, env_ids: torch.Tensor | None = None) -> None:
        """Invalidate snapshots after parameter mutations outside compiled writes.

        Compiled writes automatically invalidate snapshots when they modify
        physical parameters or reset the simulator with ``reset_overrides=True``.
        Existing read views change only when their own read program executes again.
        """
        if self._effective_parameters is not None:
            self._effective_parameters.invalidate(env_ids)

    @property
    @abc.abstractmethod
    def num_dof_pos(self) -> int:
        """Number of dof-position channels in the canonical DOF order."""

    @property
    @abc.abstractmethod
    def num_dof_vel(self) -> int:
        """Number of dof-velocity channels in the canonical DOF order."""

    @property
    @abc.abstractmethod
    def num_actuators(self) -> int:
        """Number of actuators in the canonical actuator order."""

    @property
    def num_links(self) -> int | None:
        """Number of model links, when available as backend metadata."""
        return None

    def compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        """Resolve selections and compile live state and effective parameter reads.

        Typed compiler dispatch resolves declarations against the backend-owned
        scene entity map; numerical model compilation is not needed.
        Native programs own their readback storage. Core coordinates which
        parameter rows need refreshing without exposing cache state to backends.
        """
        parameters = {}
        state = {}
        for key, query in queries.items():
            if isinstance(query, OverrideParameterQuery):
                parameters[key] = query
            else:
                state[key] = query
        if not parameters or self._effective_parameters is None:
            return self._compile_reads(queries)
        cached = CachedParameterReadProgram(self._compile_reads(parameters), self._effective_parameters)
        if not state:
            return cached
        return CombinedReadProgram(tuple(queries), self._compile_reads(state), cached)

    @abc.abstractmethod
    def _compile_reads(self, queries: Mapping[str, SimDataQuery]) -> ReadProgram:
        """Compile uncached native readbacks, serving stable views for every key.

        Equal declarations may share storage. Every served view must be float32
        with leading dimension ``num_envs``. Each execution refreshes the selected
        rows from actual simulator values, including effective parameters.
        """

    @abc.abstractmethod
    def step(self, substeps: int, result: torch.Tensor | None = None) -> None:
        """Advance every row by ``substeps`` physics steps.

        When ``result`` is provided, write one backend-specific numerical status
        code per row into it instead of raising for row-level failures. A zero
        code means success; nonzero codes are opaque backend-specific failures.
        Failed rows may have partially advanced and must be reset before reuse.
        ``result`` is caller-owned output storage with shape ``(num_envs,)``
        and dtype ``torch.int32``; every element is overwritten by this call.

        Time advancement belongs exclusively to the control/training loop;
        reset never steps physics.
        """

    def create_renderer(
        self,
        config: RenderConfig,
        *,
        num_envs: int,
        render_spacing: float,
    ) -> SimRenderer:
        """Create this backend's renderer using its own model and data.

        Optional capability: render-less backends report the gap loudly.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide rendering")

    def sample_terrain_height(self, geom_name: str, env_ids: torch.Tensor | None, xy: torch.Tensor) -> torch.Tensor:
        """Sample terrain height at ``(rows, ..., 2)`` query points for selected rows.

        ``None`` selects the full batch. Explicit indices must be unique and in bounds.
        The result follows caller row order and resides on :attr:`device`.

        Optional capability covering both height-field and flat ground geoms;
        backends without terrain sampling report the gap loudly.
        """
        raise NotImplementedError(f"{type(self).__name__} does not provide terrain sampling")

    @abc.abstractmethod
    def _compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        """Compile native model facts after entering the public backend boundary."""

    def compile_model(self, queries: Iterable[ModelQuery]) -> SimModel:
        """Lower the scene surface and model-query declarations into one model."""
        with execution_device_context(self.device):
            return self._compile_model(queries)

    @property
    @abc.abstractmethod
    def entity_map(self) -> SceneEntityMap:
        """Scene routing built at backend construction, shared with model metadata."""

    def compile_writes(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool = False,
        reset_overrides: bool = True,
        forward_kinematics: bool = True,
    ) -> WriteProgram:
        """Lower named write declarations into one executable write program.

        Typed write dispatch resolves against the backend-owned scene entity map.
        With ``reset=True``, set ``reset_overrides=False`` to preserve existing
        physical parameter overrides before applying the declared writes.
        Invalidate cached parameters only when clearing overrides or writing physical parameters.
        """
        program = self._compile_writes(
            writes, reset=reset, reset_overrides=reset_overrides, forward_kinematics=forward_kinematics
        )
        invalidates = (reset and reset_overrides) or any(
            isinstance(write, ParameterOverrideWrite) for write in writes.values()
        )
        if not invalidates or self._effective_parameters is None:
            return program
        return InvalidatingWriteProgram(program, self._effective_parameters)

    def _compile_writes(
        self,
        writes: Mapping[str, SimWrite],
        *,
        reset: bool,
        reset_overrides: bool,
        forward_kinematics: bool,
    ) -> WriteProgram:
        """Compile original write declarations; callers use compile_writes for invalidation."""
        raise NotImplementedError(f"{type(self).__name__} does not provide write compilation")


__all__ = [
    "RenderConfig",
    "SimBackend",
    "SimRenderer",
]
