# Writing ManagerEnv Environments

`ManagerEnv` is the manager-workflow frontend: actions, commands, resets, observations,
rewards, and terminations are not hand-written in the environment class. Instead they are
declared term by term in the config groups of `ManagerBasedEnvCfg`, and the manager
runtime executes them as batched torch kernels. It suits tasks with many terms
that reuse composable mdp terms, such as locomotion and whole-body tracking.

For choosing between the workflows, see the
[Building Environments Overview](index.md). This page first shows a minimal skeleton to
establish the whole picture, then walks through each term group: what it does and how to
define one.

## A minimal skeleton

The manager workflow does not subclass `ManagerEnv`: write a `ManagerBasedEnvCfg`
config, then register the generic environment class under the environment name:

```python
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.manager import (
    ManagerBasedEnvCfg,
    ManagerEnv,
)

# —— the config groups are declared below and omitted here for brevity ——

@registry.envcfg("my-task")
@configclass
class MyTaskEnvCfg(ManagerBasedEnvCfg):
    scene: SceneCfg = SceneCfg(file="my_model.xml")
    actions: ActionsCfg = ActionsCfg()          # at least one action term is required
    observations: ObservationsCfg = ObservationsCfg()  # the policy group is required
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


registry.env("my-task")(ManagerEnv)
```

After completing and registering the config groups, initialize the environment before
building a network from its observation spec:

```python
import torch


env = registry.make("my-task", num_envs=64)
state = env.initialize()
spec = env.observation_spec
policy = torch.nn.Linear(spec.policy.space.shape[0], env.action_space.shape[0])
obs = state.obs["policy"]
```

`initialize()` returns the first-frame state. Reading `env.observation_spec` or `env.state`
before calling it raises `RuntimeError`; accessing these properties does not initialize
the environment automatically.

Each config group is a `@configclass` data class whose field names are the term names
and whose values are term config objects. Factory methods receive `BuildContext`: use
`ctx.cfg`, `ctx.model`, `ctx.num_envs`, `ctx.actions`, and `ctx.commands` for configuration,
model data, and already-created terms rather than accessing a whole environment. Numerical
callbacks receive `ManagerContext`; the two contexts serve different stages.
Its `ctx.actions` is typed as `Mapping[str, ActionState]`, `ctx.commands` as
`Mapping[str, CommandTerm]`, and `ctx.sim` and `ctx.metrics` as `Mapping[str, torch.Tensor]`.
These mappings are ordinary `dict` objects at runtime with keys fixed after construction;
callbacks only read entries or update tensors in place, without changing the mapping structure.
Import `Mapping` from `collections.abc`. The sections below cover each group and how to define it.

## Lifecycle

`ManagerEnv` also inherits `ArrayEnv`; the step sequence and the auto-reset / truncation
semantics match DirectEnv. The manager frontend's public currency is uniformly torch:
`step(actions)` takes floating-point action tensors; `reset(env_ids)` (including
`sim_reset_ids`) takes integer `torch.Tensor`s, e.g. `env.reset(torch.tensor([0, 2], dtype=torch.long))`; passing a
numpy array raises a `TypeError`. The figure below integrates the term callbacks into the
pipeline: green parts run inside manager kernels — plain functions the manager runtime
resolves by signature and dispatches as batched tensor calls — purple parts are the
manager's host-side Python callbacks, and blue parts are the framework — the
orchestrating stages and its own data plumbing:

```{image} /_static/images/tutorial/manager-env-lifecycle-light.svg
:alt: ManagerEnv single control step pipeline with a done-row branch: apply_action → physics_step → compute_transition → truncation check → done? splits done rows into auto-reset microflow and alive rows toward compute_observation
:class: only-light
```

```{image} /_static/images/tutorial/manager-env-lifecycle-dark.svg
:alt: ManagerEnv single control step pipeline with a done-row branch: apply_action → physics_step → compute_transition → truncation check → done? splits done rows into auto-reset microflow and alive rows toward compute_observation
:class: only-dark
```

Two differences from DirectEnv: term callbacks are not hand-written in the environment
class — they are declared in the config groups and executed as batched torch kernels by
the manager runtime; numerical kernels are compiled and cached on first use. Changes such as dynamic reset
batch widths can still trigger specialization; compilation is not guaranteed to stop after startup.

## Action terms (actions)

**What they do**: each control step, an action term transforms the policy's action batch
into actuator controls and writes them to the simulator. Each term's action space
(one-dimensional `Box`, float32) is concatenated in declaration order into the
environment's `action_space`, and the policy action is split the same way when
distributed to the terms.

**How to define one**: an action term has two parts —

1. An `ActionCfg` subclass declaring static parameters and the actuator route; its
   `__call__(ctx, actuators)` returns the runtime term. With `actuator_names` an empty
   tuple `()` means the term writes no actuator targets; `None` selects all actuators,
   and explicit names select only the listed ones. An actuator may belong to only one term.
2. An `ActionState` subclass — a plain frozen dataclass — holds the term's persistent
   state (`torch.Tensor` fields, one row per environment) and static model data
   (scalars or batch-free tensors); the manager appends the shared raw-action history
   (`action_queue`, `action_ptr`). An `ActionTerm` subclass takes
   `(action_space, state)` in `__init__` and implements `_process(actions)` — transform
   the action batch into this term's routed actuator controls — and `_reset(env_ids)` —
   clear persistent state for selected rows. The base class owns the raw-action
   history: its `process()` / `reset()` wrap yours.

```python
@dataclass(frozen=True, slots=True)
class MyJointActionState(ActionState):
    default_angles: torch.Tensor     # static model data: per-actuator default pose (A,)
    action_scales: torch.Tensor      # static model data: per-actuator scale (A,)


class MyJointAction(ActionTerm):
    state: MyJointActionState

    def _process(self, actions: torch.Tensor) -> torch.Tensor:
        return actions * self.state.action_scales + self.state.default_angles

    def _reset(self, env_ids: torch.Tensor) -> None:
        ...  # resample per-episode randomization for the reset rows


@configclass(kw_only=True)
class MyJointActionCfg(ActionCfg):
    actuator_names: tuple[str, ...] | None = None
    scale: float = 0.5

    def __call__(self, ctx: BuildContext, actuators) -> ActionTerm:
        default_angles = ...  # (A,) resolved from the robot's default key pose
        state = MyJointActionState(
            action_queue=torch.zeros((ctx.num_envs, 2, len(actuators)), dtype=torch.float32),
            action_ptr=torch.zeros(1, dtype=torch.int64),
            default_angles=default_angles,
            action_scales=torch.full((len(actuators),), self.scale),
        )
        space = joint_position_action_space(actuators, default_angles, self.scale)
        return MyJointAction(space, state)
```

## Observation terms (observations)

**What they do**: assemble simulator state and commands into named observation groups.
`policy` is required; `value` is optional and supplies independent critic observations.
Tasks can declare additional groups such as `goal`. Term outputs are concatenated in
declaration order within each group; each group has its own history length. The group
names and spaces are described by `env.observation_spec.groups`, and values are read as
`state.obs["policy"]` or `state.obs["goal"]`.

The RL provider explicitly selects the groups it consumes and either concatenates them
or passes them separately to the network. Publishing a `goal` group does not automatically
add it to every provider's actor input. Commands continue to own target updates and resets;
a goal observation term only reads the current target representation. Future reference
frames within a goal are not observation history.

**How to define one**: write a plain function that returns an observation tensor and
configure it with `FuncObservationCfg`, without a separate config subclass for a simple
observation. For example, this function computes the gravity direction in the robot's base frame:

```python
import torch

from motrix_env_core.manager.context import ManagerContext
from motrix_env_core.manager.observations import FuncObservationCfg, UniformNoiseCfg
from motrix_env_core.math.quaternion import rotate_inverse


def projected_gravity_obs(ctx: ManagerContext) -> torch.Tensor:
    base_quat = ctx.sim["robot_base_quat"]  # (N, 4), declared in queries
    gravity = base_quat.new_zeros((base_quat.shape[0], 3))
    gravity[:, 2] = -1.0
    return rotate_inverse(base_quat, gravity)  # (N, 3)


gravity = FuncObservationCfg(func=projected_gravity_obs)
```

Annotate the first parameter as `ManagerContext` and the return as `torch.Tensor`.
Return a two-dimensional `(N, D)` tensor: `N` is the environment count and `D > 0` is
the fixed single-frame width; no `size` declaration is needed.
The first `initialize()` formally resets all environments, reads simulation data, and
updates commands before calling the raw observation functions with real tensors to infer
widths from their `(N, D)` outputs. The framework then allocates observation and history
buffers, builds the full numerical kernels, and computes the first frame. Subsequent
`reset()` calls reuse the spec and kernels without probing widths or rebuilding the full
numerical program.

The function only reads state; it must not modify inputs or advance commands. It may
return an input view because the framework copies the result before processing it.
Keep the output shape independent of tensor values. The real-tensor probe itself allows
`.item()`, but observation functions must still satisfy `torch.compile` execution
constraints: `.item()` and data-dependent Python branches can cause graph breaks or
compilation failures. This is not a guarantee that arbitrary Python logic can be compiled.
Pass other function parameters by name through `FuncObservationCfg(params={...})`.

When constructing an observation requires model lookup or static argument assembly,
define an `ObservationTermCfg` subclass whose `__call__(ctx: BuildContext)` returns
`ObsTerm(dispatch, *args)`:

```python
from motrix_env_core.manager.observations import ObservationTermCfg, ObsTerm


@configclass(kw_only=True)
class ProjectedGravityObsCfg(ObservationTermCfg):
    def __call__(self, ctx: BuildContext) -> ObsTerm:
        return ObsTerm(projected_gravity_obs)
```

Configure noise through the config's `noise` field rather than adding it inside the
observation function. `UniformNoiseCfg(amplitude=a)` adds symmetric uniform noise in
`[-a, a)` only when the group's `enable_corruption=True`. The group switch defaults
to `False`, so a term's configured noise alone does not enable it.
Postprocessing applies noise, then `clip`, then `scale`: `clip=(min, max)` limits the
observation range, while `scale` adjusts network input magnitude. Values above 1
amplify the input; positive values below 1 attenuate it. Noise amplitudes and clipping
bounds use signal units before scaling. These transforms change neither simulation
state nor the returned source tensor. The following policy group combines noise and
history configuration.

### Configuring observation history

Set `history_length` on `ManagerObservationGroupCfg` independently for each group:

```python
from motrix_env_core.manager.observations import ManagerObservationGroupCfg, ManagerObservationsCfg


@configclass
class PolicyObsCfg(ManagerObservationGroupCfg):
    history_length: int = 3
    enable_corruption: bool = True
    gravity: ProjectedGravityObsCfg = ProjectedGravityObsCfg(noise=UniformNoiseCfg(amplitude=0.05))


@configclass
class ObservationsCfg(ManagerObservationsCfg):
    policy: PolicyObsCfg = PolicyObsCfg()
```

By default, only the current frame is returned (group `history_length=None`, term
`history_length=0`). A positive history length includes the current frame. This single-term
example has a frame width of 3 and a returned policy width of 9, flattened from oldest to newest.
`env.observation_spec.policy.frame_space` describes one frame, while `.space` describes
the final window. At episode start or reset, the actual first frame is repeated to fill
the window; history from the previous episode is not retained.

Declare simulation inputs through the environment's `queries` group, or pass a
`SimDataQuery` as a term argument — see the Queries section below.

## Reward terms (rewards)

**What they do**: each control step, a reward term scores the current state with a
scalar; the total reward is `ctrl_dt * sum(weight * term_value)` — a positive
`weight` rewards, a negative one penalizes.

**How to define one**: a reward term is a `RewardTermCfg` subclass (the base carries
`weight: float`) whose `__call__(ctx)` returns `RewardTerm(dispatch, *args)`. The
dispatch has the shape `def xxx_reward(ctx, *args) -> torch.Tensor` — one score per
environment — and reads declared data through `ctx.sim["key"]`.

```python
def base_height_reward(ctx: ManagerContext, target_z: float,
                       sigma: float) -> torch.Tensor:
    error = ctx.sim["robot_base_pos"][:, 2] - target_z
    return torch.exp(-(error * error) / (sigma * sigma))


@configclass(kw_only=True)
class BaseHeightRewardCfg(RewardTermCfg):
    target_z: float
    sigma: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        return RewardTerm(base_height_reward, self.target_z, self.sigma)
```

## Termination terms (terminations)

**What they do**: each control step, a termination term outputs a boolean per
environment; any true term ends the episode as `terminated` (as opposed to the
time-limit `truncated`).

**How to define one**: a termination term is a `TerminationTermCfg` subclass whose
`__call__(ctx)` returns `TerminationTerm(dispatch, *args, metric_names=(...))`. The
dispatch has the shape `def xxx_termination(ctx, *args) -> torch.Tensor` — a boolean
mask, one per environment; the optional `metric_names` register per-environment
quantities the dispatch writes into `ctx.metrics` as readable metrics.

```python
def bad_orientation_termination(ctx: ManagerContext, threshold: float) -> torch.Tensor:
    tilt_sq = ...  # squared tilt of the base, per environment
    ctx.metrics["base_tilt"][:, 0] = tilt_sq
    return tilt_sq > threshold * threshold


@configclass(kw_only=True)
class BadOrientationTerminationCfg(TerminationTermCfg):
    threshold: float

    def __call__(self, ctx: BuildContext) -> TerminationTerm:
        return TerminationTerm(bad_orientation_termination,
                               self.threshold,
                               metric_names=("base_tilt",))
```

## Reset events (events)

**What they do**: on initialization, explicit or automatic episode resets, and sim-only
resets requested by a command term, reset events rewrite the simulator state of selected
environment rows — initial poses, velocities, joint angles, ... Command reset hooks run
first, then reset events run in `events` declaration order. They share one compiled reset
kernel and one reset write program, with a single backend reset submission.

**How to define one**: subclass `EventCfg` with `mode="reset"`; `__call__(ctx)` returns
`EventTerm(dispatch, *args, mode="reset", sim_writes={...})`. `sim_writes` declares which
simulator state the event writes (`BodyPositionWrite`, `JointVelocityWrite`, ...; the dict
keys are the write channels inside the dispatch). The dispatch computes the values to write.
Its signature is `(ctx: ManagerContext, env_ids: torch.Tensor, sim_writes: Mapping[str, torch.Tensor], *static)`.
`ctx` and query arguments retain the full batch of `N` environments. `env_ids` contains
this pass's `K` original environment row indices; gather full-batch inputs with these
indices. Only `sim_writes` is compact: row `j` writes environment `env_ids[j]`, so do
not index these write buffers by `env_ids` again.
`sim_writes` is also an ordinary `dict` at runtime with fixed keys; the dispatch writes
its tensors in place without changing the mapping structure.

```python
from collections.abc import Mapping

from motrix_env_core.manager.events import EventCfg, EventTerm, ManagerEventsCfg


def _reset_body_pos(ctx: ManagerContext, env_ids: torch.Tensor,
                    sim_writes: Mapping[str, torch.Tensor],
                    spawn: tuple[float, float, float],
                    noise: tuple[float, float, float]) -> None:
    position = sim_writes["position"]  # compact (K, ...) rows for this reset pass
    ...  # write the randomized initial position


@configclass(kw_only=True)
class BodyPosResetCfg(EventCfg):
    mode: str = "reset"
    spawn: tuple[float, float, float]
    noise: tuple[float, float, float] = (0.02, 0.02, 0.005)

    def __call__(self, ctx: BuildContext) -> EventTerm:
        return EventTerm(
            _reset_body_pos,
            self.spawn,
            self.noise,
            mode=self.mode,
            sim_writes={"position": BodyPositionWrite((base_link,))},
        )


@configclass
class EventsCfg(ManagerEventsCfg):
    body_position: BodyPosResetCfg = BodyPosResetCfg(spawn=(0.0, 0.0, 0.5))
```

The example uses a `ManagerEventsCfg` typed group. A plain dictionary is also supported:
`cfg.events = {"body_position": BodyPosResetCfg(spawn=(0.0, 0.0, 0.5))}`.
The same `events` group accepts `mode="step"` events on every control step and
`mode="interval"` events with `interval_range_s=(low, high)` (finite bounds satisfying
`0 < low <= high`); reset events do not use that interval setting.
All reset write routes must be disjoint: declaration order does not allow one event to
overwrite another event's route. `ctx.sim` remains the pre-reset snapshot during dispatch;
reads are refreshed after the shared write program is submitted.

## Command terms (commands)

**What they do**: maintain command state and advance it every cycle — velocity command
sampling, curriculum, reference-motion progression, ... A command term also publishes
per-environment metrics: declare tensor fields with `metric(name=...)` (or
`metric(name=..., scalar=True)` for batch-level gauges) and read them back through
`env.state.metrics` / `env.metrics`. Most tasks can reuse built-in commands and
never need a custom one.

**How to define one**: a command term is a `CommandCfg` subclass whose `__call__(ctx)`
returns a `CommandTerm` subclass — a plain frozen dataclass — implementing three
instance-method callbacks:

| Callback          | Runs in           | Responsibility                                              |
| ----------------- | ----------------- | ------------------------------------------------------------ |
| `update(ctx)`     | evaluate kernel   | update this cycle's derived command data                     |
| `advance(ctx)`    | transition kernel | advance persistent command state; setting `ctx.sim_reset_requested` requests the row's simulator state be recomputed at the end of the step |
| `reset(ctx, env_ids, episode_reset)` | reset kernel | reset persistent command state for the `K` original environment indices in `env_ids`; the aligned bool `(K,)` `episode_reset` is true for episode resets and false for sim-only resets |

The instance-method signature is
`reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None`.
All three hooks receive the same full-batch `ManagerContext` (`N` rows); reset selection
is passed explicitly, not stored on the context. Gather/scatter the live command state
using `env_ids`, and gate episode-specific statistics on `episode_reset`.
`episode_reset` is a bool `(K,)` tensor aligned with `env_ids`: `True` means an
episode-level reset, including initialization and explicit restarts; `False` means
only the simulator is reset and the current episode continues. It is not `terminated`
and does not necessarily mean a previous episode has ended.
`ctx.terminated[env_ids]` gives the selected rows of the current transition's
termination union (the evaluate kernel writes it before reward terms run, so
reward terms may read the current-step termination directly; command `update`
hooks run earlier and, during an ordinary `step()`, see the buffer already
cleared to `False`, not the previous transition's union). Preserve any required
previous-transition flags explicitly in command-owned state.
Sim-only resets do not restart episode bookkeeping or clear action history.

## Queries (queries)

**What they do**: declare the simulation data and structural information terms need;
the framework compiles the declarations into batched reads. `queries.data` holds
simulation data queries (`JointPositionQuery`, `LinkPositionQuery`, ...) and
`queries.model` holds model queries (`ActuatorKpQuery`,
`BodyJointPositionLimitsQuery`, ...).

**How to declare them**: usually filled in the config's `__post_init__` from the robot
configuration:

```python
def __post_init__(self) -> None:
    joint_names = ...  # resolved from scene.objs.robot
    base_link = ...    # base link name
    self.queries.data["robot_dof_pos"] = JointPositionQuery(joints=joint_names)
    self.queries.model["robot_joint_position_limits"] = BodyJointPositionLimitsQuery(body=base_link)
```

Terms can also pass `SimDataQuery` objects as arguments to `ObsTerm`, `RewardTerm`, and
other numerical terms; the framework collects the queries and supplies their tensors at invocation.
Explicit environment declarations are merged by key; declarations sharing a key must be
exactly equal or the config fails. How queries are compiled and executed is covered in
[SimBackend: Decoupling from the Simulator](sim_backend.md).

## Registration and variants

- **The config is registered before the environment class**; the registry validates
  that the class inherits an `ArrayEnv` frontend base (`ManagerEnv` or `DirectEnv`),
  so never specify a frontend type manually.
- The first docstring line and the `zh_CN:` line serve as the environment's English and
  Chinese descriptions.
- Multiple presets of one environment are derived through config factories: a variant
  overrides only what differs from the shared config (for example lowering one reward
  weight).

The built-in `microduck-ball-balance` environment (source under
`motrix_envs/src/motrix_envs/locomotion/ball_balance/microduck.py`) shows the factory
form:

```python
@registry.envcfg("microduck-ball-balance")
def make_microduck_ball_balance_cfg() -> MicroduckBallBalanceEnvCfg:
    """Balance on top of a basketball with Microduck.

    zh_CN: 让 Microduck 双脚站在篮球上并保持平衡。
    """
    return MicroduckBallBalanceEnvCfg()


registry.env("microduck-ball-balance")(ManagerEnv)
```

Once registered, preview it with `mxlab view env=<name>` and start training
by creating a Task as described in [Task Configuration](../training/task_config.md).
