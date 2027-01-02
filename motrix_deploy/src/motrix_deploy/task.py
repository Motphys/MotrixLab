# Copyright Motphys Technology Co., Ltd. 2025, 2026
# SPDX-License-Identifier: Apache-2.0

"""Complete task control entry point and installed task discovery."""

from abc import ABC, abstractmethod
from importlib import metadata
from typing import Any, ClassVar, Generic, TypeVar

from motrix_deploy.artifact.schema import TaskSpec
from motrix_deploy.contracts import FloatArray, RobotSpec, RobotState
from motrix_deploy.operator import OperatorProfileCfg
from motrix_deploy.policy import Policy
from motrix_deploy.runtime.context import ControlContext
from motrix_deploy.runtime.lifecycle import ControllerStep
from motrix_env_core.config.scene.base import RobotCfg
from motrix_env_core.input import CommandBinding, InputDevice

CommandT = TypeVar("CommandT")


class DeployTask(ABC, Generic[CommandT]):
    """Implement Controller and own task phases, without robot handles or scheduling."""

    spec_type: ClassVar[type[TaskSpec]]

    @classmethod
    def default_duration_s(cls, spec: TaskSpec, control_period_s: float) -> float | None:
        """Artifact-owned playback budget, if no CLI duration is supplied."""
        return None

    def __init__(self, *, settings: dict[str, Any] | None = None) -> None:
        """Reject execution settings unless the concrete task supports them."""
        if settings:
            raise ValueError(f"{type(self).__name__} does not support execution settings")

    @abstractmethod
    def reset(self, state: RobotState) -> None: ...

    @abstractmethod
    def step(self, state: RobotState, context: ControlContext[CommandT]) -> ControllerStep: ...

    @abstractmethod
    def request_stop(self) -> None: ...

    @abstractmethod
    def validate_command(self, command: CommandT | None) -> None:
        """Validate external input at the application assembly boundary."""

    @property
    def command_bounds(self) -> tuple[FloatArray, FloatArray] | None:
        """Planar velocity command bounds, or None for autonomous tasks."""
        return None

    def configure_simulation_robot(self, robot: RobotCfg) -> None:
        """Apply task-specific artifact settings to a fresh robot before scene compilation."""

    def prepare(
        self,
        *,
        simulation: bool,
        device: InputDevice | None = None,
        spawn_pose: str | None = None,
    ) -> CommandBinding[CommandT] | None:
        """Assemble this task's command source from the available input.

        One assembly hook at the application boundary: tasks own how their
        command type is produced from the single operator input device, if
        any, and the simulation's spawn pose name. Autonomous tasks need no
        command binding.
        """
        self.validate_command(None)
        return None

    def configure_operator(self, profile: OperatorProfileCfg | None) -> None:
        """Accept task-owned command wiring before ``prepare`` assembles its binding."""
        if profile is not None and profile.planar_velocity is not None:
            raise ValueError(f"{type(self).__name__} does not support planar velocity operator input")

    @property
    def operator_hint(self) -> str | None:
        """One-line operator key reference, or None when no operator input is attached."""
        return None


TASK_ENTRY_POINT_GROUP = "motrix_deploy.tasks"


def available_tasks() -> tuple[str, ...]:
    """List installed tasks without importing their implementations."""
    return tuple(sorted({entry.name for entry in metadata.entry_points(group=TASK_ENTRY_POINT_GROUP)}))


def load_task_type(name: str) -> type[DeployTask[Any]]:
    entries = tuple(metadata.entry_points(group=TASK_ENTRY_POINT_GROUP))
    matches = [entry for entry in entries if entry.name == name]
    if not matches:
        supported = ", ".join(sorted({entry.name for entry in entries})) or "none"
        raise ValueError(f"Unsupported deployment task {name}; available tasks: {supported}")
    if len(matches) != 1:
        raise ValueError(f"Multiple deployment task plugins provide {name}")
    task_type = matches[0].load()
    if not isinstance(task_type, type) or not issubclass(task_type, DeployTask):
        raise TypeError(f"Deployment task plugin {name} must provide a DeployTask type")
    return task_type


def create_task(
    spec: TaskSpec,
    robot: RobotSpec,
    policy: Policy,
    steps: int | None = None,
    artifact: Any | None = None,
    *,
    settings: dict[str, Any] | None = None,
) -> DeployTask[Any]:
    """Construct a task; ``artifact`` supplies file payloads for tasks that reference them."""
    return load_task_type(spec.name)(spec, robot, policy, steps=steps, artifact=artifact, settings=settings)


__all__ = ["DeployTask", "create_task", "available_tasks", "load_task_type"]
