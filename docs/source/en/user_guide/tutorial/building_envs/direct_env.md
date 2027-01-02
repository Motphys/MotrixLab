# Writing DirectRLEnv Environments

`DirectRLEnv` is MotrixLab's direct-workflow frontend: the environment implementation holds
the backend-neutral simulator interface `SimBackend` directly (accessed as `self.sim`)
and implements action application, rewards, termination, and observations inside fixed
lifecycle hooks. It suits tasks with highly custom logic that do not need declarative
per-term composition of rewards, observations, and terminations.

This page starts with a complete minimal example to build the overall picture, then
unfolds the concepts behind it; for when to choose DirectRLEnv over the manager workflow,
see the [Building Environments Overview](index.md).
## A minimal example

The built-in `cartpole` environment (full source under
`motrix_envs/src/motrix_envs/basic/cartpole/`) shows the pattern. A DirectRLEnv environment
consists of a **config class** and an **environment class**, each registered separately:

```python
import os

import gymnasium as gym
import numpy as np
import torch

from motrix_env_core import registry
from motrix_env_core.rl.env import ArrayEnvState
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.rl.direct import DirectRLEnv, DirectRLEnvCfg
from motrix_env_core.observations import ObservationGroupSpec, ObservationSpec
from motrix_env_core.sim import DofPositionQuery, DofVelocityQuery
from motrix_env_core.sim.selection.actuator import ActuatorSelector
from motrix_env_core.sim.selection.joint import JointSelector
from motrix_env_core.sim.write import CtrlTargetsWrite, JointPositionWrite, JointVelocityWrite

model_file = os.path.dirname(__file__) + "/cartpole.xml"

_SIM_DATA_QUERIES = {
    "dof_pos": DofPositionQuery(),
    "dof_vel": DofVelocityQuery(),
}


@registry.envcfg("cartpole")
@configclass
class CartPoleEnvCfg(DirectRLEnvCfg):
    """Move a cart to keep an inverted pendulum upright.

    zh_CN: 移动小车以保持倒立摆直立。
    """

    scene: SceneCfg = SceneCfg(file=model_file)
    max_episode_seconds: float = 10
    reset_noise_scale: float = 0.01


@registry.env("cartpole")
class CartPoleEnv(DirectRLEnv):
    def __init__(self, cfg: CartPoleEnvCfg, num_envs=1, backend: str | None = None):
        super().__init__(cfg, num_envs, backend=backend)
        self.sim_data = self.sim.compile_reads(_SIM_DATA_QUERIES)
        self._ctrl_writes = self.sim.compile_writes(
            {"ctrl": CtrlTargetsWrite(selection=ActuatorSelector(entity=None))}
        )
        self._reset_program = self.sim.compile_writes(
            {
                "position": JointPositionWrite(
                    selection=JointSelector(entity=None, names=("slider", "hinge"))
                ),
                "velocity": JointVelocityWrite(
                    selection=JointSelector(entity=None, names=("slider", "hinge"))
                ),
            },
            reset=True,
        )
        self._action_space = gym.spaces.Box(-3.0, 3.0, (1,), dtype=np.float32)
        self._observation_spec = ObservationSpec(
            {"policy": ObservationGroupSpec(gym.spaces.Box(-np.inf, np.inf, (4,), dtype=np.float32))}
        )

    @property
    def observation_spec(self) -> ObservationSpec:
        return self._observation_spec

    @property
    def action_space(self):
        return self._action_space

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        rows = env_ids.numel()
        scale = self._cfg.reset_noise_scale
        self._reset_program.buffer("position")[env_ids] = (
            torch.rand(rows, 2, dtype=torch.float32) * 2.0 - 1.0
        ) * scale
        self._reset_program.buffer("velocity")[env_ids] = (
            torch.rand(rows, 2, dtype=torch.float32) * 2.0 - 1.0
        ) * scale
        self._reset_program.execute(env_ids)
        self.sim_data.execute(env_ids)

    def apply_action(self, actions: torch.Tensor, state: ArrayEnvState):
        self._ctrl_writes.buffer("ctrl").copy_(actions)
        self._ctrl_writes.execute()

    def compute_transition(self, state: ArrayEnvState):
        self.sim_data.execute()
        dof_pos = self.sim_data["dof_pos"]
        cart_pos, angle = dof_pos[:, 0], dof_pos[:, 1]
        state.reward[:] = 1.0
        state.terminated[:] = angle.isnan() | (angle.abs() > 0.2) | (cart_pos < -0.8) | (cart_pos > 0.8)

    def compute_observation(self, state: ArrayEnvState):
        obs = torch.cat([self.sim_data["dof_pos"], self.sim_data["dof_vel"]], dim=-1)
        state.obs.policy.copy_(obs)
```

Once registered, preview it with `mxlab view env=cartpole` and start
training by creating a Task as described in
[Task Configuration](../training/task_config.md).

Three core elements of DirectRLEnv are visible in the example:

1. The **config** inherits `DirectRLEnvCfg` and declares the scene and task parameters;
2. The **environment class** compiles queries and read/write programs against `self.sim`
   in its constructor — see [SimBackend: Decoupling from the Simulator](sim_backend.md);
3. The **task logic** lives in the four lifecycle hooks `_reset_idx` / `apply_action` /
   `compute_transition` / `compute_observation`.

The next section builds the big picture with the lifecycle figure, before the details of
the config and the SimBackend programs.

## Lifecycle

`DirectRLEnv` inherits `ArrayRLEnv`: the step / auto-reset / truncation lifecycle is owned by
the base class and must not be re-implemented in subclasses. In the `step(actions)`
sequence below, the four orange-highlighted stages are exactly what a direct workflow
fills in:

```{image} /_static/images/tutorial/direct-env-lifecycle-light.svg
:alt: DirectRLEnv single control step pipeline: apply_action (hook), physics_step, compute_transition (hook), truncation check, auto-reset (_reset_idx(env_ids)), compute_observation (hook)
:class: only-light
```

```{image} /_static/images/tutorial/direct-env-lifecycle-dark.svg
:alt: DirectRLEnv single control step pipeline: apply_action (hook), physics_step, compute_transition (hook), truncation check, auto-reset (_reset_idx(env_ids)), compute_observation (hook)
:class: only-dark
```

Hooks a subclass implements:

| Hook                                        | Responsibility                                                                        |
| ------------------------------------------- | -------------------------------------------------------------------------------------- |
| `_reset_idx(env_ids)`                            | Write reset state (randomized initial poses, ...) for the selected rows; the framework schedules observation publication |
| `apply_action(actions, state)`              | Write the action into the simulator (usually ctrl targets)                             |
| `compute_transition(state)`                 | Execute the read program and derive `state.reward`, `state.terminated`, ...; this is the only full data refresh of a step and must **not** write `state.obs` |
| `compute_observation(state)`                | Assemble `state.obs` purely from already refreshed simulator data, without further reads |
| `observation_spec` / `action_space`        | Defined as properties, usually pre-built in `__init__`; observations use `ObservationSpec` with `policy` described by `ObservationGroupSpec` |

If your custom Direct environment overrides `reset`, rename that method to `_reset_idx`.
Do not publish observations in this hook. It can read the previous episode lengths from
`self.state.episode_steps[env_ids]`. The framework clears only the selected rows' counters
once the hook returns.

In `_reset_idx(env_ids)`, initialize sensor samples, delay queues, and observation history
only for the selected rows. Update them once per control step in `compute_transition(state)`.

In `compute_observation(state)`, use cached inputs to fill every group in the supplied
`state.obs`. An explicit partial reset may recompute the full batch but publish only the
selected rows. Drawing noise, updating caches, or advancing history here would also affect
other rows.

Semantics:

- `terminated` marks episode-ending conditions such as task failure; `truncated` marks
  the time limit at `max_episode_steps`. `ArrayRLEnv` combines both into `done` and
  triggers auto-reset. For rows that reset automatically, `step()` returns the new episode's
  initial observation in `state.obs`, not the previous episode's final observation.
- Actions, observations, rewards, termination flags, and reset indices all use `torch.Tensor`.
  Use batched Torch tensor operations over the environment dimension; plain loops are only
  allowed over a fixed number of joints, feet, or terms. NumPy in the example only declares
  Gym space dtypes and infinite bounds; it does not imply a NumPy runtime frontend.
- Constants (initial poses, space definitions, query names) are precomputed in
  `__init__` or config construction, not recreated inside the step loop.


## Configuration

`DirectRLEnvCfg` inherits `EnvCfg`; direct-workflow configs are written as
`class MyEnvCfg(..., DirectRLEnvCfg)`. `EnvCfg` provides these common fields:

| Field                 | Meaning                                                              |
| --------------------- | -------------------------------------------------------------------- |
| `scene`               | `SceneCfg`, the scene and model source; required, `validate()` fails otherwise |
| `sim`                 | `SimCfg`, simulation parameters (`dt`, `solver_iterations`, ...)     |
| `ctrl_dt`             | Control step in seconds, default `0.01`                              |
| `max_episode_seconds` | Maximum episode length in seconds, converted to `max_episode_steps = max_episode_seconds / ctrl_dt`; `None` means unlimited |
| `render_spacing`      | Spacing between environments in grid rendering                       |

Each control step advances the simulation by `sim_substeps = round(ctrl_dt / sim.dt)`
physics substeps, so `sim.dt` must be less than or equal to `ctrl_dt`. Model files and
simulation parameters are covered in [Setting Up the Physics Scene](scene.md).



## Environment registration

DirectRLEnv and ManagerBasedRLEnv use the same registration mechanism. Register the config and environment
under matching Env IDs, then publish a callback so installed applications can discover them.

### Register configs and environments

- **The config is registered before the environment class**: `@registry.env("name")`
  requires a config with the same name registered via `@registry.envcfg("name")`.
- The config registration target may be a config class or a zero-argument factory with
  a return type annotation (useful for returning customized config instances).
- The registry identifies the Direct/Manager workflow from the class hierarchy. Both `DirectRLEnv`
  and `ManagerBasedRLEnv` use the Torch tensor frontend; never specify the frontend type manually.
  Select the simulator with `sim`, independently of the frontend tensor type.
- The first docstring line and the `zh_CN:` line of the config serve as the
  environment's English and Chinese descriptions shown in the environment overview.

### Publish an environment package

Declare one provider callback for your environment package in `pyproject.toml`:

```toml
[project.entry-points."motrix_env_core.envs"]
my-project = "my_project.envs:register"
```

Define the zero-argument callback in `my_project/envs/__init__.py`:

```python
def register() -> None:
    # Import configs before the environment modules that use their registrations.
    from my_project.envs import my_robot_cfg  # noqa: F401
    from my_project.envs import my_robot_env  # noqa: F401
```

Keep `@registry.envcfg("my-robot")` and `@registry.env("my-robot")` in those modules.
A provider callback can register multiple environments; Env IDs remain in the decorators rather
than being repeated as entry-point mappings.

After installing the package, create the environment by name without a registration import:

```python
from motrix_env_core import registry

env = registry.make("my-robot", num_envs=1)
```

The first environment query loads all installed providers, once per process. Provider loading and
registration errors are reported to the caller; a provider with missing dependencies can prevent
discovery even when a different Env ID was requested. Install each provider's required dependencies.

Environment packages own environment registration, not training presets. The consuming project
supplies its Task YAML files through its configuration directory or Hydra search path; see
[Task Configuration and CLI Overrides](../training/task_config.md).
