# Writing ManagerBasedRLEnv Environments

`ManagerBasedRLEnv` is the manager-workflow frontend: actions, commands, resets, observations,
rewards, and terminations are not hand-written in the environment class. Instead they are
declared term by term in the config groups of `ManagerBasedRLEnvCfg`, and the manager
runtime executes them as batched torch kernels. It suits tasks with many terms
that reuse composable mdp terms, such as locomotion and whole-body tracking.

For choosing between the workflows, see the
[Building Environments Overview](index.md). This page first shows a minimal skeleton to
establish the whole picture, then walks through each term group: what it does and how to
define one.

## A minimal skeleton

Define a configuration that inherits from `ManagerBasedRLEnvCfg`, then register `ManagerBasedRLEnv` under the same environment name.

```python
from motrix_env_core import registry
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import SceneCfg
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv, ManagerBasedRLEnvCfg

# —— the config groups are declared below and omitted here for brevity ——

@registry.envcfg("my-task")
@configclass
class MyTaskEnvCfg(ManagerBasedRLEnvCfg):
    scene: SceneCfg = SceneCfg(file="my_model.xml")
    actions: ActionsCfg = ActionsCfg()          # at least one action term is required
    observations: ObservationsCfg = ObservationsCfg()  # the policy group is required
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()


registry.env("my-task")(ManagerBasedRLEnv)
```

After completing and registering the config groups, initialize the environment before
building a network from its observation spec:

```python
import torch


env = registry.make("my-task", num_envs=64)
state = env.reset()
spec = env.observation_spec
policy = torch.nn.Linear(spec.policy.space.shape[0], env.action_space.shape[0])
obs = state.obs["policy"]
```

`env.reset()` returns the first-frame state. Reading `env.observation_spec` or `env.state`
before initialization raises `RuntimeError`; accessing these properties does not initialize
the environment automatically.

The outer observation config declares group names as `@configclass` fields. Each observation
group declares terms only in its `terms` dictionary, whose keys are term names; group-level
options such as history and the corruption switch are configured separately from `terms`.
Other manager config groups can declare terms as `@configclass` fields, whose names are term
names and whose values are term config objects. Factory methods receive `BuildContext`: use
`ctx.cfg`, `ctx.num_envs`, `ctx.actions`, and
`ctx.commands` for configuration and already-created terms rather than accessing a whole environment.
Declare model Inputs, live Queries, and explicit Writes in functional `params`; actions declare
simulator dependencies through the config's `simbinding` property, while commands use that property
only for live Queries. Numerical terms may bind a `SimModelDeclaration` producing a Tensor or valid
kernel-data; structural metadata stays in the build layer, as explained in “Build-time model dependencies”.
Annotate the first argument of shared numerical callbacks with `ManagerContext`. For callbacks that read reward, termination, truncation or episode step counts, import `RLManagerContext` from `motrix_env_core.rl.manager.context` and use it for that argument.
Its `ctx.actions` is typed as `Mapping[str, ActionTerm]`, `ctx.commands` as
`Mapping[str, CommandTerm]`, and `ctx.metrics` as `Mapping[str, torch.Tensor]`.
`ManagerContext` has no simulator data mapping; bind explicit Tensor arguments using Query declarations.
These mappings are ordinary `dict` objects at runtime with keys fixed after construction;
callbacks only read entries or update tensors in place, without changing the mapping structure.
The environment's `action_terms`, `command_terms`, and `observation_groups` return structurally
read-only mapping views. They borrow the same runtime objects but do not allow adding, deleting,
or replacing entries; each term or Tensor retains its own state-access contract.
Import `Mapping` from `collections.abc`. The sections below cover each group and how to define it.

## Lifecycle

`ManagerBasedRLEnv` and `DirectRLEnv` share the step and auto-reset lifecycle of `ArrayRLEnv`.
Direct applies the configured time limit by default. For Manager to truncate at `max_episode_seconds`,
add `FuncTerminationCfg(func=time_out, time_out=True)` to `terminations`.
The Manager frontend uses torch tensors.
`step(actions)` takes floating-point action tensors; `reset(env_ids)` (including
`sim_reset_ids`) takes integer `torch.Tensor`s, e.g. `env.reset(torch.tensor([0, 2], dtype=torch.long))`; passing a
NumPy array raises a `TypeError`. After initialization, to reset only the simulator without
ending episodes, pass an empty tensor of episode IDs explicitly:
`env.reset(torch.empty(0, dtype=torch.long), sim_reset_ids=ids)`, where `ids` is the tensor
of target rows. Simulator-only resets preserve episode lengths and publish no new observations.

The figure below integrates the term callbacks into the
pipeline: green parts run inside manager kernels — plain functions the manager runtime
resolves by signature and dispatches as batched tensor calls — purple parts are the
manager's host-side Python callbacks, and blue parts are the framework — the
orchestrating stages and its own data plumbing:

```{image} /_static/images/tutorial/manager-env-lifecycle-light.svg
:alt: ManagerBasedRLEnv control step: done rows reset their episodes, then join simulator-only rows for a simulator reset before all rows receive observations.
:class: only-light
```

```{image} /_static/images/tutorial/manager-env-lifecycle-dark.svg
:alt: ManagerBasedRLEnv control step: done rows reset their episodes, then join simulator-only rows for a simulator reset before all rows receive observations.
:class: only-dark
```

Two differences from DirectRLEnv: term callbacks are not hand-written in the environment
class — they are declared in the config groups and executed as batched torch kernels by
the manager runtime; numerical kernels are compiled and cached on first use. Changes such as dynamic reset
batch widths can still trigger specialization; compilation is not guaranteed to stop after startup.

## Action terms (actions)

**What they do**: each control step, an action term transforms the policy's action batch
into actuator controls and writes them to the simulator. Each term's action space
(one-dimensional `Box`, float32) is concatenated in declaration order into the
environment's `action_space`, and the policy action is split the same way when
distributed to the terms.

**How to define one**: prefer an existing action config. This example selects all robot
actuators and produces joint-position targets around the default pose; `action_scale`
scales policy actions into target-position offsets. Outputs are clamped to nominal actuator
control bounds; an undefined range leaves both bounds unlimited.

```python
from motrix_env_core.mdp.action import JointPositionActionCfg
from motrix_env_core.sim.selection.actuator import ActuatorSelector

joint_action = JointPositionActionCfg(
    actuators=ActuatorSelector("robot"),
    action_scale=0.5,
    use_default_offset=True,
)
```

**Custom action**: suppose the policy outputs controls directly in `[-1, 1]` and the term
clips each control to the actuator’s nominal range. The config builds the space and the term. It uses `bounds`
to determine the action dimension and stores the bounds on the term for clipping at each step:

```python
from collections.abc import Mapping
from dataclasses import dataclass

import gymnasium as gym
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.actions import ActionCfg, ActionTerm
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.sim.model import SimModelDeclaration
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.write import SimWrite


@dataclass(frozen=True)
class ClippedControl(ActionTerm):
    bounds: torch.Tensor

    def process(self, ctx: ManagerContext, actions: torch.Tensor) -> None:
        targets = actions.clamp(min=self.bounds[:, 0], max=self.bounds[:, 1])
        self.sim["ctrl"].copy_(targets)


@configclass(kw_only=True)
class ClippedControlCfg(ActionCfg):
    @property
    def simbinding(self) -> dict[str, SimModelDeclaration | SimDataQuery | SimWrite]:
        if self.actuators is None:
            raise ValueError("ClippedControl requires actuators")
        return {"bounds": self.actuators.default_range, "ctrl": self.actuators.write.ctrl}

    def action_space(self, *, model: Mapping[str, torch.Tensor]) -> gym.spaces.Box:
        return gym.spaces.Box(-1.0, 1.0, shape=(model["bounds"].shape[0],))

    def __call__(
        self, ctx: BuildContext, *, model: Mapping[str, torch.Tensor]
    ) -> ClippedControl:
        return ClippedControl(bounds=model["bounds"])
```

Declare all simulator dependencies in `ActionCfg.simbinding`. Both `action_space()` and `__call__()`
receive the same read-only `model` mapping. It contains only the model inputs under their declared keys
(the `bounds` Tensor in this example) and is empty if there are no model dependencies.
The Manager calls `action_space()` and validates the returned `Box` before calling `__call__()` to build the term.
The framework binds `raw_history` before making the term available. Do not allocate, pass in, or update the history yourself.
Store only model values or derived quantities needed at runtime on the term, not the mapping or the space.

Define the term as a `@dataclass(frozen=True)`. Its `self.sim` contains only live Queries and Writes,
not model values such as `bounds`. Queries read the latest refreshed, read-only full-batch snapshot.
In `process(ctx, actions)`, treat the borrowed action slice as read-only and
fill declared Writes in place without replacing mapping entries. The framework does not infer outputs
from return values or actuator routes. For processing state such as a filter, store the Tensors on the
term and optionally implement `reset(env_ids: torch.Tensor) -> None` to reset selected rows.

`ctx` is the live context borrowed for the callback. Do not store it on the term. Action processing runs
before physics advances, so `ctx.episode_steps` counts completed control steps in each environment's current
episode and `ctx.common_steps` counts completed control steps for the environment instance as a whole.
Neither counter includes the current step.

**Reading raw actions**: `ctx.actions[name]` is the same term as `env.action_terms[name]`. Observations
and rewards can read its processed results or call `current()`, `previous()`, and `history(offset)` for
raw policy actions. `ActionCfg.history_length` includes the current frame and defaults to 2, the minimum.
For example, set it to 3 to read the action from two control steps ago with `history(2)`. Offsets must
be integers satisfying `0 <= offset < history_length`. Valid slots not yet filled return zeros.

For each term, `ActionManager.process_actions(ctx, actions)` records that term's raw action before calling
its `process(ctx, actions)`. Do not assume other terms in `ctx.actions` have processed this step's actions.
On episode reset,
`ActionManager.reset()` clears the selected history rows before calling the term's `reset()`, leaving
the shared cursor and other rows unchanged. A simulator-only reset preserves history and skips the action reset.

Each control step first executes due interval events in `apply_action`, after action-shape validation.
The fused pre-physics kernel then runs **process → step events**, computing outputs into buffers only.
`physics_step()` submits step-state writes and applied controls together before advancing physics;
with delay enabled, control history advances once before submission. Interval writes do not implicitly refresh reads:
subsequent action and step-event Queries still read the latest refresh snapshot, not the state after interval writes.
Action processing runs once for the full environment batch per control step, not as a callback on every physics substep.

Actuator-target delay is a Manager control setting, not a simulator or physical actuator property, and is not configured on action terms:

```python
from motrix_env_core.config.scene.actuator import RefActuatorCfg

cfg.scene.objs.robot.actuators = {
    "all": RefActuatorCfg(delay_min_lag=0, delay_max_lag=1),
}
```

`BodyCfg.actuators: dict[str, ActuatorCfg] | None` combines new actuators and references to
imported actuators.
`JointActuatorCfg` supplies `joint_name`, `ctrl_range`, and `force_range` for new
`MotorActuatorCfg` and `PositionActuatorCfg` declarations. `RefActuatorCfg` references
imported actuators in the owning body; it has no `entity` field and does not copy or
change their gains, damping, or limits. Its optional `names` and `patterns` are mutually
exclusive and use entity-local **actuator** names, not target joint names. Omit both to
select all imported actuators. Unknown names, unmatched patterns, and overlapping
selections are errors.

The dictionary also determines which actuators the model contains:

- `None` preserves imported actuators; `{}` removes them all.
- A nonempty dictionary of only new declarations replaces imported actuators; its keys
  become the new entity-local actuator names.
- If any `RefActuatorCfg` is present, all imported actuators remain, including unselected
  ones. New declarations append; their names and joint targets must not
  collide with imported actuators or other new declarations. Wrapper keys identify reference groups and their independent delay groups, not actuator names.

Wrapper-only configuration preserves keyframe controls and activation state. Removing,
replacing, or appending actuators clears keyframe controls and activation state while
preserving joint positions and velocities.

`ActuatorCfg.delay_min_lag/delay_max_lag` specify an inclusive nonnegative range in **control steps**.
Each actuator declaration defines one group; RefActuatorCfg can reference several imported actuators. Groups must not overlap. Actuators need not target joints: the delay layer does not interpret control values by actuator type.
Each environment samples a lag independently per group at reset, shared within the group until the next reset.
Only ActionTerm declares and fills actuator controls; every event mode prohibits `CtrlTargetsWrite`.
Manager advances history once after computing action requests and before physics, holding one applied target across all physics substeps.
Raw action history, feedback, and gains are not delayed. DirectRLEnv rejects nonzero delay settings; direct backend writes remain immediate.

After reset, Manager reads actual actuator controls to seed the selected rows' delay history and
resamples their lags. It does not infer position targets from joint coordinates or force motor targets
to zero. Native reset controls do not guarantee holding the final reset pose; Action owns any control
targets the task needs, including actuator coordinates and transmission conversion.
Delay is not automatically carried into XML exports or deployment.

`JointPositionActionCfg.action_space()` derives the per-actuator policy bounds for the `Box`
from control ranges, offsets, and scales.

`ActionCfg.actuators: ActuatorSelector | None` defaults to `ActuatorSelector("robot")`,
selecting all actuators of that scene entity. Supply `ActuatorSelector(entity="robot", names=(...))`
to choose entity-local actuator names, not target joint names. `None` reserves no actuator
route; there is no `actuator_names` config field. An actuator route may belong to only one
action term. The position-control example requires a nonempty selection, and its Write
uses the same selection as its model Inputs.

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
from motrix_env_core.sim.read import SimDataQuery
from motrix_env_core.sim.selection.link import RootLinkSelector


def projected_gravity_obs(ctx: ManagerContext, *, base_quat: torch.Tensor) -> torch.Tensor:
    gravity = base_quat.new_zeros((base_quat.shape[0], 3))
    gravity[:, 2] = -1.0
    return rotate_inverse(base_quat, gravity)  # (N, 3)


gravity = FuncObservationCfg(
    func=projected_gravity_obs,
    params={"base_quat": RootLinkSelector(entity="robot").quaternion},
)
```

Annotate the first parameter as `ManagerContext` and the return as `torch.Tensor`.
Return a two-dimensional `(N, D)` tensor: `N` is the environment count and `D > 0` is
the fixed single-frame width; no `size` declaration is needed.
The first `reset()` formally resets all environments, reads simulation data, and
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

Use `FuncObservationCfg` directly when all inputs can be expressed in `params`.
For observations that require task-specific build-time assembly, an
`ObservationTermCfg` subclass may return `ObsTerm(dispatch, *args, kwargs={...})`
from `__call__(ctx: BuildContext)`. Declare backend ModelQueries directly before model
compilation through functional `params` or a real consumer's Action `simbinding`,
as described below; do not resolve Inputs or Selectors inside the numerical function.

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
class ObservationsCfg(ManagerObservationsCfg):
    policy: ManagerObservationGroupCfg = ManagerObservationGroupCfg(
        terms={
            "gravity": FuncObservationCfg(
                func=projected_gravity_obs,
                params={"base_quat": RootLinkSelector(entity="robot").quaternion},
                noise=UniformNoiseCfg(amplitude=0.05),
            ),
        },
        history_length=3,
        enable_corruption=True,
    )
```

By default, only the current frame is returned (group `history_length=None`, term
`history_length=0`). A positive history length includes the current frame. This single-term
example has a frame width of 3 and a returned policy width of 9, flattened from oldest to newest.
`env.observation_spec.policy.frame_space` describes one frame, while `.space` describes
the final window. At episode start or reset, the actual first frame is repeated to fill
the window; history from the previous episode is not retained.

Bind simulation inputs as Tensor arguments using `SimDataQuery`; replace the example
`entity` with the actual scene object key — see the Queries section below.

## Reward terms (rewards)

**What they do**: each control step, a reward term scores the current state with a
scalar; the total reward is `ctrl_dt * sum(weight * term_value)` — a positive
`weight` rewards, a negative one penalizes.

**How to define one**: write a plain function returning a `(N,)` score tensor and
bind its inputs with `FuncRewardCfg`. Query data arrives through explicit
`torch.Tensor` parameters; static values and model Inputs are declared in `params`.

```python
from motrix_env_core.rl.manager.rewards import FuncRewardCfg


def base_height_reward(ctx: ManagerContext, base_pos: torch.Tensor,
                       target_z: float, sigma: float) -> torch.Tensor:
    error = base_pos[:, 2] - target_z
    return torch.exp(-(error * error) / (sigma * sigma))


height = FuncRewardCfg(
    func=base_height_reward,
    params={
        "base_pos": RootLinkSelector(entity="robot").position,
        "target_z": 0.8,
        "sigma": 0.1,
    },
    weight=1.0,
)
```

For task-specific build-time assembly, a `RewardTermCfg` subclass may return
`RewardTerm(dispatch, *args, kwargs={...})` from `__call__(ctx: BuildContext)`.
A config subclass is not needed just to forward the same function parameters.

### Keeping reward state across steps

Use `FuncRewardCfg` above if only the current height matters. To reward a robot for reaching
the target height on two consecutive steps, track a separate streak for each environment.
The term below returns 1 on the second and each subsequent qualifying step. Falling below
the target clears the streak and returns 0.

```python
from dataclasses import dataclass

import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext, ManagerContext
from motrix_env_core.rl.manager.rewards import RewardRuntime, RewardTerm, RewardTermCfg
from motrix_env_core.sim.selection.link import RootLinkSelector


@dataclass(frozen=True)
class HoldHeight(RewardRuntime):
    streak: torch.Tensor

    def update(self, ctx: ManagerContext, *, base_pos: torch.Tensor, target_z: float) -> None:
        reached = base_pos[:, 2] >= target_z
        self.streak.copy_(torch.where(reached, self.streak + 1, 0))

    def compute(self, ctx: ManagerContext) -> torch.Tensor:
        return (self.streak >= 2).float()

    def reset(self, ctx: ManagerContext, env_ids: torch.Tensor) -> None:
        self.streak[env_ids] = 0


@configclass(kw_only=True)
class HoldHeightCfg(RewardTermCfg):
    target_z: float

    def __call__(self, ctx: BuildContext) -> RewardTerm:
        runtime = HoldHeight(streak=torch.zeros(ctx.num_envs, dtype=torch.long))
        return RewardTerm(runtime, kwargs={
            "base_pos": RootLinkSelector(entity="robot").position,
            "target_z": self.target_z,
        })


hold_height = HoldHeightCfg(target_z=0.8, weight=1.0)
```

Add `hold_height` to the `rewards` config group. Pass an **instance** of a `RewardRuntime`
subclass to `RewardTerm`, not the class itself. Use `@dataclass(frozen=True)` to keep the
fields fixed. Update private tensors in place and keep them out of `ctx`.

- **Update**: after checking termination on each control step, the framework calls `update`
  once on every stateful reward term before computing any rewards. Bind live queries and constants
  through `RewardTerm`'s `kwargs` as shown. Only `update` receives these arguments.
- **Score**: `compute` is read-only and returns raw scores of shape `(N,)`. The term still
  runs when `weight=0`.
- **Reset**: at initialization and on subsequent episode resets, the framework calls `reset`
  after `episode_reset` events and before resetting metrics. `ctx` remains full-batch;
  clear only the original environment rows selected by `env_ids`. Simulation-only resets
  do not call `reset`.

SuperMimic imagined tasks do not support `RewardRuntime`.

## Termination terms (terminations)

**What they do**: each control step, a termination term outputs a boolean per
environment; any true term ends the episode as `terminated` (as opposed to the
time-limit `truncated`).

**How to define one**: use `FuncTerminationCfg(func=..., params=..., metric_names=...)`
with a plain function returning a `(N,)` boolean tensor. The optional `metric_names`
register per-environment quantities the dispatch writes into `ctx.metrics` as readable
metrics. For task-specific build-time assembly, a `TerminationTermCfg` subclass may
return `TerminationTerm(dispatch, *args, metric_names=(...))` from `__call__(ctx)`.
The ball-balance example directly binds feet from the robot's raw semantic attributes,
without applying `resolve_name()` before constructing the selector:

```python
from motrix_env_core.rl.manager.terminations import FuncTerminationCfg
from motrix_env_core.sim.selection.link import LinkSelector, RootLinkSelector
from motrix_envs.locomotion.ball_balance.mdp.terminations import ball_escaped_termination


# In a config factory that receives the robot configuration:
feet = LinkSelector(
    entity="robot", names=(robot.left_foot_link_name, robot.right_foot_link_name)
)
ball_escaped = FuncTerminationCfg(
    func=ball_escaped_termination,
    params={"feet_pos": feet.position, "ball_pos": RootLinkSelector("ball").position, "threshold": 0.20},
    metric_names=("ball_feet_distance",),
)
```

Here `feet_pos` retains the two-link axis. The function compares the squared horizontal
distance between the ball center and the feet midpoint with `threshold ** 2`, and
publishes that squared distance as `ball_feet_distance`.

## Event terms (events)

**What they do**: choose when each event runs in `events`. Events within each mode run in declaration order.

- `mode="step"` runs after action processing and before physics advances on each control step.
- `mode="post_physics"` runs once per control step after physics advances and simulator data refreshes.
  It runs in the evaluate kernel before `CommandTerm.update(ctx)`. Bind inputs through `params`
  in `FuncEventCfg`. The callback `func(ctx, env_ids, **params)` receives all environment row IDs in
  `env_ids`. It can use the latest snapshot to update tensors in `ctx.shared` in place for commands
  and rewards to read on the same step, but cannot declare `SimWrite`. Initialization, resets, and
  extra observation calls do not trigger this event.
- `mode="episode_reset"` runs only for rows starting a new episode (initialization, explicit or automatic
  episode resets). It skips simulator-only resets and runs before managers and command terms reset.
  The event can read the pre-reset step counts (`ctx.episode_steps[env_ids]`) and bound inputs, and update
  shared task state. It cannot declare simulator writes (`SimWrite`).
- `mode="sim_reset"` runs after command `reset` hooks for all reset rows, including simulator-only resets.
  Use it to set initial poses, velocities, or joint angles. Command reset hooks and these events share one
  compiled reset kernel. A single write program submits all simulator writes to the backend in one call.

The two reset modes compile separately. Use batched Tensor operations in callbacks and avoid `.item()`
and Python branches that depend on Tensor values. If neither `episode_reset` events nor stateful rewards
are configured, the framework stages metrics directly without compiling an extra episode reset kernel.

**Update difficulty per episode**: add the following `shared` and `events` entries to the environment
configuration. `DifficultyCfg` allocates one value per environment. Difficulty starts at 0 on first
initialization and then scales with the previous episode length, reaching 1 at 500 steps in this example.
Command terms can read `ctx.shared["difficulty"]` in their subsequent `reset` hooks. Simulator-only resets
leave difficulty unchanged.

```python
import torch

from motrix_env_core.config import configclass
from motrix_env_core.manager.context import BuildContext
from motrix_env_core.rl.manager.context import RLManagerContext
from motrix_env_core.manager.events import FuncEventCfg
from motrix_env_core.manager.shared import SharedDataCfg


@configclass
class DifficultyCfg(SharedDataCfg):
    def __call__(self, ctx: BuildContext) -> torch.Tensor:
        return torch.zeros(ctx.num_envs)


def update_difficulty(ctx: RLManagerContext, env_ids: torch.Tensor, *, target_steps: int) -> None:
    steps = ctx.episode_steps[env_ids].float()
    ctx.shared["difficulty"][env_ids] = (steps / target_steps).clamp(0.0, 1.0)


shared = {"difficulty": DifficultyCfg()}
events = {
    "difficulty": FuncEventCfg(
        mode="episode_reset", func=update_difficulty, params={"target_steps": 500}
    )
}
```

**Reset simulator state**: the `sim_reset` event below restores the default position.
Declare model constants, live queries, and write targets explicitly in `params`,
including nested string-keyed Mappings:

```python
from collections.abc import Mapping

from motrix_env_core.manager.events import FuncEventCfg, ManagerEventsCfg
from motrix_env_core.sim.selection.body import BodySelector


def reset_body_position(ctx: ManagerContext, env_ids: torch.Tensor, *,
                        default_position: torch.Tensor,
                        writes: Mapping[str, torch.Tensor]) -> None:
    writes["position"].copy_(default_position)


body = BodySelector("robot")


@configclass
class EventsCfg(ManagerEventsCfg):
    body_position: FuncEventCfg = FuncEventCfg(
        func=reset_body_position,
        mode="sim_reset",
        params={
            "default_position": body.default_position,
            "writes": {"position": body.write.position},
        },
    )
```

`ctx` and Query arguments retain all N rows. `env_ids` contains the K selected original
row indices; gather full-batch inputs with these indices. `sim_reset` Write leaves have compact
K rows: row j corresponds to `env_ids[j]`; do not index them by `env_ids` again.
Here the output shape is `(K, 3)`, with the batch-free `(3,)` default position broadcast
to selected rows. `writes` and `sim_writes` are ordinary parameter names: neither receives
an automatically injected mapping or has to be the third argument. Declare each input and
output explicitly; Mapping keys stay fixed and only output Tensors are updated in place.
The framework recursively collects Input, Query, and Write declarations from the complete
params tree, including function defaults.
A custom `EventCfg` may return `EventTerm(dispatch, *args, kwargs={...}, mode=self.mode)`.
It uses the same two leading runtime arguments `(ctx, env_ids)` and explicit parameter-tree
binding; declare Writes in its args/kwargs rather than a separate write mapping.

The example uses a `ManagerEventsCfg` typed group. A plain dictionary is also supported,
for example `cfg.events = {"body_position": EventsCfg().body_position}`.
Only `mode="interval"` events use `interval_range_s=(low, high)` (finite bounds satisfying `0 < low <= high`).
All `sim_reset` write routes must be disjoint: declaration order does not allow one event to
overwrite another event's route. Every event mode prohibits `CtrlTargetsWrite` (including nested arguments and function defaults);
only ActionTerm provides controls. Every event mode accepts Query-valued parameters that
read the full-batch snapshot from the latest refresh; event execution adds no refresh.
Events in the same reset read the pre-reset simulator snapshot, not pending simulator writes from other events.

Simple built-in resets and physical randomization use ordinary `make_*_cfg(...)` factories returning
`FuncEventCfg`. Joint resets explicitly declare aligned reference positions, one `position_limits`
Tensor, and position/velocity Writes; they do not obtain limits from actions.
Joint scale, actuator force range, and contact response randomization directly bind the
corresponding `ModelQuery` (also a `SimModelDeclaration`), using nominal values obtained during model
compilation rather than live effective-parameter readback.
`SimModelDeclaration` only reads model facts; it does not modify the model or nominal Tensors.
Each component owns its randomization-specific derived data.

To randomize inertia at reset, use `FuncEventCfg(func=randomize_link_inertia, mode="sim_reset", params=...)`.
In `params`, bind `nominal=links.default_inertia`, `moments=links.write.principal_moments`, and
`axes=links.write.principal_axes`, and set `log_range` and `shear_range`.
Use a tuple to retain the target axis even for one link, for example `LinkSelector(names=("pelvis",))`.
On each trigger, the function converts read-only nominal inertia to second moments, validates physical consistency
and sampling ranges, then samples for the `K` environments being reset and the `T` selected links.
It writes principal moments to `moments` with shape `(K, T, 3)` and principal-axis orientations to `axes`
as `xyzw` quaternions with shape `(K, T, 4)`.

Factories still validate other randomization ranges and cross-component contact impedance constraints.
For joint armature, damping, and friction-loss randomization, `operation="scale"` samples a
multiplier from `ranges`, while `operation="abs"` samples absolute values directly.
Inertia instead uses specialized `log_range` / `shear_range` settings.

## Command terms (commands)

**What they do**: maintain command state and advance it every cycle — velocity command
sampling, curriculum, reference-motion progression, ... A command term also publishes
per-environment metrics: declare tensor fields with `metric(name=...)` (or
`metric(name=..., scalar=True)` for batch-level gauges) and read them back through
`env.state.metrics`; numerical terms access declared per-environment metrics through `ctx.metrics`. Most tasks can reuse built-in commands and
never need a custom one.

**How to define one**: subclass `CommandCfg` and return a `CommandTerm` subclass instance
—a plain frozen dataclass—from `__call__(ctx: BuildContext)`. The config owns resource construction
and buffer allocation: prepare fields when creating the term. The term implements three
instance-method callbacks:

| Callback          | Runs in           | Responsibility                                              |
| ----------------- | ----------------- | ------------------------------------------------------------ |
| `update(ctx)`     | evaluate kernel   | update this cycle's derived command data                     |
| `advance(ctx)`    | transition kernel | advance persistent command state; setting `ctx.sim_reset_requested` requests the row's simulator state be recomputed at the end of the step |
| `reset(ctx, env_ids, episode_reset)` | reset kernel | reset persistent command state for the `K` original environment indices in `env_ids`; the aligned bool `(K,)` `episode_reset` is true for episode resets and false for sim-only resets |

For live simulator data, override the config's `simbinding` property:

```python
@property
def simbinding(self) -> dict[str, SimDataQuery]:
    return {"base_pos": RootLinkSelector("robot").position}
```

`CommandCfg.simbinding` defaults to `{}` and can generate Queries from config fields;
it is the command's only host-side live-input declaration.
The framework collects and resolves these `SimDataQuery` declarations, then binds full-batch Tensor
views of the latest refresh snapshot to `self.sim["base_pos"]`.
`update(self, ctx: ManagerContext) -> None` reads those views directly, without extra query arguments.
`CommandTerm` accesses bound results through `sim: dict[str, torch.Tensor]`.
Config declarations accept only live Queries, not model Inputs or Writes. Model facts remain explicit
numerical parameters, and actions or events declare writes. The bound `sim` is a plain dictionary
with fixed keys: commands neither change its structure nor write to query tensors.

The instance-method signature is
`reset(self, ctx: ManagerContext, env_ids: torch.Tensor, episode_reset: torch.Tensor) -> None`.
All three hooks in an RL environment receive the same full-batch `RLManagerContext` (`N` rows); reset selection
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

**What they do**: declare each consumer's live simulation inputs and model constants.
The framework collects these declarations automatically; there is no environment-level
query table to maintain.

**How to declare them**: bind a Query directly in functional term `params` (or native
term args/kwargs). Actions declare inputs in the config’s `simbinding` property; commands declare only live Queries
in the config’s `CommandCfg.simbinding` property. Their configs construct complete terms directly rather than
returning construction Inputs.
For example, an observation can use the joint selector directly:

```python
from motrix_env_core.manager.observations import FuncObservationCfg
from motrix_env_core.sim.selection.joint import JointSelector


def joint_positions(ctx: ManagerContext, *, position: torch.Tensor) -> torch.Tensor:
    return position


joint_position = FuncObservationCfg(
    func=joint_positions,
    params={"position": JointSelector(entity="robot").position},
)
```

A selector's live-read property returns a Query declaration; accessing the property does not read the simulator.
When the declaration is passed through the parameters above, the framework binds a borrowed, read-only Tensor
snapshot from the latest refresh. Executing a term does not implicitly refresh it.

`entity` is an object key in `scene.objs`, not a body name inside the model. `JointSelector`,
`LinkSelector`, `GeomSelector`, and `SiteSelector` use entity-local original names for both `names` and
`patterns`, before scene prefix/suffix decoration. For example, with prefix `robot/`,
select `left_knee`, not `robot/left_knee`. The framework resolves local keys through
the backend-owned `SceneEntityMap.entities[entity]`: `EntityNames.joints`, `.links`, `.geoms`, and `.sites`
map local names to engine names in backend model order. `SimModel.entity_map` references the same
map; selectors and live Read/Write resolution do not require numerical model compilation.
There is no resolved-name fallback. MotrixSim
strictly reverses the owning object's configured scene affixes; a mismatched decoration
is an error rather than a reason to guess a local name.

By default, `JointSelector` selects all joints in that object. Use `names=("left_knee", "right_knee")`
for exact names in the declared order, or `patterns=(".*_knee",)` for full-match regular
expressions; the two are mutually exclusive. Patterns keep model order by default;
`preserve_order=True` selects in pattern-group order instead. The same selector can serve
position and velocity queries. Names and entity membership are resolved at construction,
not matched during each step. Every targeted live Query and every Write requires an explicit
`selection`; exact engine joints use `JointSelector(entity=None, names=(engine_name, ...))`.
There are no raw-target arguments or implicit target defaults.
Live Queries and Writes remain original declarations: they have no `.resolve()` method or resolved state.
At construction, the framework uniformly resolves live Query targets through the backend's
`entity_map` without changing the original declaration. A single-link selector returns a string;
a collection returns an ordered tuple even for one target, so target count never determines output rank.

`RootLinkSelector(entity="robot")` selects the object's single base link. Its `.position`,
`.quaternion`, `.linear_velocity`, and `.angular_velocity` properties declare single-link signals
with shape `(N, 3)` or `(N, 4)`. `LinkSelector(entity="robot", names=("left_foot", "right_foot"))`
uses the same property names for batched link signals, retaining the link axis: `(N, L, 3)` or
`(N, L, 4)`. Its name and pattern rules match `JointSelector`, which continues to expose joint
signals through `.position` / `.velocity`. For live state alone, use these declarations directly;
do not add build-time inputs just to obtain names.
For file-only scenes or exact engine targets, use `JointSelector(entity=None, names=(...))`,
`GeomSelector(entity=None, names=(...))`, or `SiteSelector(entity=None, names=(...))`;
these require exact names and do not support discovery or patterns. `LinkSelector(entity=None, names="base")` declares a scalar engine-link
signal with the same rank as a root signal. `LinkSelector(entity=None, names=("base",))`
retains the link axis even for one link. `RootLinkSelector(entity)` always selects an entity root.

`BodySelector(entity="robot")` selects one entity root, defaulting to `"robot"`; an entity selection cannot also specify `names`.
For exact engine roots use `entity=None`: `names="base"` is scalar, while `names=("base", "object")` is an ordered collection.
Names must be nonempty and unique; patterns and scene-wide discovery are not supported. There is only one resolution entry point,
`resolve()`: strings omit the body axis and tuples retain it. Entity `.root` returns `RootLinkSelector`; engine `.root`
returns a `LinkSelector` preserving the same str/tuple form, without implicitly taking the first root.
`body.default_position` and `body.default_quaternion` return `(3,)` / `(4,)` (xyzw) for a scalar selection and
`(B, 3)` / `(B, 4)` for a collection. Body-joint numerical queries retain the body axis for collections;
selected bodies must have equal coordinate widths, otherwise compilation fails. Single-body structural queries,
such as joint names and kinematic trees, require scalar selections.
`body.write.position`, `.quaternion`, `.linear_velocity`, and `.angular_velocity` declare floating-body writes;
`.kinematic_position` and `.kinematic_quaternion` declare kinematic-body writes.
All `Body*Write` declarations use `BodySelector`. Scalar reset buffers have shape `(K, 3)` / `(K, 4)`;
collections use `(K, B, 3)` / `(K, B, 4)`, retaining the body axis even for a singleton tuple.
`BodyJoint*Query(selection=body)` selects the body's articulated joints;
use `BodySelector`, not a root-link selector, for these queries.
For single-DOF joint resets, declare `JointPositionWrite(selection=JointSelector(entity="robot"))`
and `JointVelocityWrite` with the same selection as the reference positions and limits.
These named scalar writes are distinct from `BodyJoint*Query`, which retains full articulated
coordinates, including multi-DOF joints.

Target-specific declarations use these selectors as well:

- `LinkSelector` and `GeomSelector` use the form of `names` consistently across model Queries,
  live Queries, and Writes: a string selects one target without a target axis, while a tuple
  retains that axis even for one entry. For example, geom position is `(N, 3)` for
  `names="foot"` and `(N, 1, 3)` for `names=("foot",)`; nominal link mass is a scalar Tensor
  for a string and `(L,)` for a tuple. Writes follow the same rule for their buffers.
  `GeomSelector(...).position`, `.quaternion`, and `.linear_velocity` declare
  `GeomPositionQuery`, `GeomQuaternionQuery`, and `GeomLinearVelocityQuery`, respectively, equivalent to
  passing the same explicit `selection`. They represent world position, xyzw quaternion, and linear velocity.
  `SiteSelector(...).position` and `.quaternion` declare `SitePositionQuery` and `SiteQuaternionQuery`,
  representing world position and xyzw quaternion. Sites remain collection-only, with shapes
  `(N, S, 3)` and `(N, S, 4)`, respectively. Both geom and site selectors default to
  `entity="robot"` and follow the local-name, pattern, and `preserve_order` rules of
  `JointSelector`; explicit `entity=None` requires exact engine names.
- `SensorSelector(names=(...)).values` declares `SensorValuesQuery(selection=...)`, concatenating sensor
  channels in declared exact engine-name order with shape `(N, channels)`; a string `names` also retains the channel axis.
  `RaycastCameraImageQuery(selection=SensorSelector(names="cam"),
  field="depth")` selects one sensor; `field` chooses its output, not its target.
- `LinkNetContactForceQuery(selection=...)` accepts the same scalar or collection selectors as other
  link signals, with shapes `(N, 6)` or `(N, L, 6)` respectively. `LinkSelector`'s `exclude` filters
  entity-local link names by exact name or regex for entity selections; only explicit `entity=None`
  exact-engine-name mode filters engine names. Entries containing regex metacharacters match via
  substring `search`; removing every target is an error. The `LinkSelector(...).net_contact_force`
  declaration property is equivalent.
- `GeomPairSelector(pairs=((a, b), ...)).colliding` declares `GeomPairCollidingQuery(selection=...)`,
  preserving ordered exact engine geom pairs.
  `GeomCartesianSelector(first=GeomSelector(...), second=GeomSelector(...)).colliding` declares the same Query
  for the first-major Cartesian product. Both bind `(N, P)` tensors, with `1.0` for collision and `0.0` otherwise.
- `DofPositionQuery()` and `DofVelocityQuery()` read the whole canonical world DOF space and have no selection.

Control reads and writes both require `selection=ActuatorSelector(...)`: `.ctrl` declares
`ActuatorCtrlQuery`, reading actual controls from the latest refresh, while `.write.ctrl` declares
`CtrlTargetsWrite`, providing an explicit control output buffer. With Manager delay enabled, Action
writes requested targets; actual controls may still hold an earlier target. Explicit `ActuatorSelector(entity=None)` selects all scene
actuators in engine order. With zero scene actuators these control buffers remain `(N, 0)`;
this does not permit arbitrary empty exact-name selections (`names=()`).

When randomizing joint damping, use `joints.default_damping` as the baseline for each sample
and write the result through `joints.write.damping`. To observe the damping actually used in each
environment, read `joints.damping`.
Scaling the previous effective value instead of the nominal value would compound the changes across resets.

For the physical parameters below, `default_` declares a read-only nominal model value without an environment
axis. The unprefixed property declares the effective value at the latest refresh, including per-environment
overrides. For example, joint damping has shape `(J,)` for the nominal value and `(N, J)` for the effective value.

| Selector | Nominal model value | Effective value per environment |
| --- | --- | --- |
| `ActuatorSelector` | `.default_kp` | `.kp` |
| `ActuatorSelector` | `.default_damping` | `.damping` |
| `ActuatorSelector` | `.default_force_range` | `.force_range` |
| `JointSelector` | `.default_armature` | `.armature` |
| `JointSelector` | `.default_damping` | `.damping` |
| `JointSelector` | `.default_friction_loss` | `.friction_loss` |
| `LinkSelector` | `.default_mass` | `.mass` |
| `LinkSelector` | `.default_center_of_mass` | `.center_of_mass` |
| `LinkSelector` | `.default_inertia` | `.inertia` |
| `GeomSelector` | `.default_friction` | `.friction` |
| `GeomSelector` | `.default_contact_response` | `.contact_response` |
| `GeomSelector` | `.default_contact_impedance` | `.contact_impedance` |

Declare writes through `.write`, for example `links.write.mass`. Read inertia with `links.inertia`,
but write its two components separately with `links.write.principal_moments` and `links.write.principal_axes`.
Accessing the property only creates a declaration. Bind it in `FuncEventCfg`'s `params` and fill the output
Tensor in place in the numerical callback. Writes leave nominal model values unchanged.

For geoms, `geoms.default_size` gives nominal sizes of resizable primitives and `geoms.default_local_pose`
gives nominal poses relative to the parent link. Write through `geoms.write.size` and `geoms.write.pose`,
respectively. `geoms.position` and `geoms.quaternion` read live world-space poses.

Terms can also pass `SimDataQuery` objects as arguments to `ObsTerm`, `RewardTerm`, and
other numerical terms; the framework collects the queries and supplies their tensors at invocation.
Manager deduplicates only equal original declarations. The backend compiler may share physical reads
when the source, ordered targets, and logical shape match, preserving every logical key.
These keys are outer binding names, separate from Query target selection. `ReadProgram.query(key)` returns
that key's original declaration, and `ReadProgram.view(key)` reads its Tensor view. Generated read names and the Query-to-key mapping are
internal binding metadata, not stable names for consumers to look up. Numerical functions
receive tensors through their declared parameters. How queries are compiled and executed is covered in
[SimBackend: Decoupling from the Simulator](sim_backend.md).

## Build-time model dependencies

Declare backend model facts used by numerical functions directly in functional `params` before
compilation. The framework collects and binds these Queries; no custom factory injection is needed. This reward uses the model's initial height as its target:

```python
from motrix_env_core.rl.manager.rewards import FuncRewardCfg
from motrix_env_core.sim.selection.body import BodySelector


def initial_height_reward(ctx: ManagerContext, *, initial_position: torch.Tensor,
                          base_pos: torch.Tensor, sigma: float) -> torch.Tensor:
    error = base_pos[:, 2] - initial_position[2]
    return torch.exp(-(error * error) / (sigma * sigma))


initial_height = FuncRewardCfg(
    func=initial_height_reward,
    weight=1.0,
    params={
        "initial_position": BodySelector("robot").default_position,
        "base_pos": RootLinkSelector("robot").position,
        "sigma": 0.2,
    },
)
```

`initial_position` is the actual batch-free `(3,)` model input, while `base_pos` is the
live `(N, 3)` snapshot. Declare required `ModelQuery` objects directly in functional `params`
(including nested Mappings and function defaults) or the Action config's `simbinding`. The framework collects them before model
compilation and shares results for equal original declarations. Ordinary `SimModelDeclaration` reads
only compiled facts; it must not hide additional model-query dependencies. Numerical inputs accept
only Tensors or valid kernel-data. Model inputs and nominal Tensors are read-only; components own
operation-specific derived data. Do not read `ctx.model` or manually call Input/Selector `resolve()`
in term factories or numerical callbacks.

The built-in `JointPositionActionCfg.__call__()` returns a `JointPositionActionTerm`. In ordinary mode, the config’s `simbinding` declares
the following simulator leaves; `default_position` is declared only when using the default pose:

| `simbinding` key | Declaration | Shape / meaning |
| --- | --- | --- |
| `ctrl_range` | `self.actuators.default_range` (`ActuatorControlRangeQuery`) | `(A, 2)`, nominal control bounds |
| `ctrl` | `CtrlTargetsWrite` | `(N, A)`, explicit control output buffer |
| `default_position` | `ActuatorJointPositionQuery(selection=..., key_pose="default")` | `(A,)`, named default pose, only with `use_default_offset=True` |

`ActuatorControlRangeQuery`, also declared by `ActuatorSelector.default_range`, reads raw nominal
control bounds for any actuator type; a missing range (`None`) becomes `(-inf, inf)`.
The position action directly binds `self.actuators.default_range` in both modes without adding
POSITION-type or defined-range requirements.

`action_scale` must be finite and positive; ordinary mode uses this static setting directly. Enabling
`JointPositionActionCfg.action_scales_by_effort_limit_over_p_gain` additionally declares
`kp` (`self.actuators.default_kp`, `(A,)`) and `force_range` (`self.actuators.default_force_range`, `(A, 2)`),
and uses `action_scale * max(abs(force_range)) / kp`. Force bounds must be finite with a positive
maximum absolute value; zero nominal kp produces zero scale.
The factory computes offsets and scales at build time. The term exposes them as two `(A,)` Tensors,
`action_offsets` and `action_scales`. Actions compute `actions * action_scales + action_offsets`, clamp to actuator
`ctrl_range`, and write `self.sim["ctrl"]`.

With `JointPositionActionCfg.use_default_offset=True`, `ActuatorJointPositionQuery(key_pose="default")`
provides the named `"default"` key pose. The factory uses `model["default_position"]` as the action
offset, ignoring the scalar `offset` setting. The backend compiles the requested named pose
directly in selected actuator order. This is distinct from initial-state Queries: choosing another `init_key_pose` for reset
does not change the action offset. Missing poses or targets, or joints without one scalar per named
joint, are construction errors in this mode.
With `use_default_offset=False`, no pose Input is declared and no default key pose is required or read.
The scalar `offset: float = 0.0` broadcasts to an `(A,)` offset. For example,
`JointPositionActionCfg(use_default_offset=False, offset=0.1)` uses a constant 0.1 offset.

Actuator nominal fields use `ActuatorKpQuery`, `ActuatorDampingQuery`,
`ActuatorControlRangeQuery`, `ActuatorForceRangeQuery`, and `ActuatorTypeQuery` from
`motrix_env_core.sim.model`. Each implements `ModelQuery`, inheriting the `SimModelDeclaration` resolve protocol, and
accepts only `selection=ActuatorSelector(...)`, defaulting to `ActuatorSelector()`
(the `robot` entity). An entity uses local actuator names; explicit
`ActuatorSelector(entity=None)` selects the whole scene in engine actuator order,
with optional engine-name `names` or `patterns`. All nominal fields support this explicit
scene selection; public queries do not accept an `actuators` tuple.
Declare queries directly in functional `params` or the Action `simbinding` snapshot;
Direct environments include them explicitly in their model-compilation query list.
There are no hidden query dependencies or automatic compilation.
`ActuatorTypeQuery` returns structural `tuple[ActuatorType, ...]` metadata, not a numerical
callback input. `ActuatorJointPositionQuery` explicitly requests a named pose for selected
actuator joint targets; it must also be declared before compilation.
`SceneEntityMap.actuator_joint_targets` maps engine actuator names only to engine JOINT targets
and omits non-joint transmissions.
Position-action outputs are clamped to `ctrl_range`, not joint limits.
Rewards and resets that need joint limits declare `JointPositionLimitsQuery(selection=joints)`
(or `joints.default_position_limits`), binding one `(J, 2)` `position_limits` Tensor.
Column 0 is the lower bound and column 1 the upper bound; numerical functions use
`position_limits[:, 0]` and `position_limits[:, 1]`.
They do not read limits from the action term or its `sim` mapping.

The G1 walk deploy exporter still requires the resolved action offset to equal
`RobotSpec.default_joint_position`; arbitrary offsets are not added to the artifact schema.

`ActuatorSelector` also provides `.ctrl` and `.write.ctrl`, plus independent nominal model
Queries `.default_kp`, `.default_damping`, `.default_range`, and `.default_force_range`; there is no `.specs`
bundle. The nominal-field properties return the corresponding canonical model Queries.
Gains have shape `(A,)`, ranges `(A, 2)`, without an environment axis; absent range bounds become `(-inf, inf)`.
Nominal values are construction-time constants, not readback of effective physical overrides.
Joint armature, damping, and friction loss, link inertia, and geom contact response / impedance
Queries likewise accept only their corresponding `selection` (`JointSelector`, `LinkSelector`,
or `GeomSelector`), not raw target tuples. Each model Query's `compile_with` resolves its selector
and passes concrete arguments directly to the typed hook, keeping the original declaration as the result identity.
Consumers use only backend `compile_model`, `compile_reads`, and `compile_writes`;
compiler hooks are backend-private, not public compiler properties.
A missing gain on a selected actuator is an error, not an implicit zero; unselected actuators
do not require that gain. Action routes retain ordered engine-name tuples, not actuator specs.

For model facts, declare a canonical Query from `motrix_env_core.sim.model` before compilation:

| Query | Resolved construction type and meaning |
| --- | --- |
| `InitialBasePositionQuery(selection=BodySelector(...))` | `torch.Tensor`, initial position: scalar `(3,)`, tuple `(B, 3)`, without an environment axis |
| `InitialBaseQuaternionQuery(selection=BodySelector(...))` | `torch.Tensor`, initial xyzw quaternion: scalar `(4,)`, tuple `(B, 4)`, without an environment axis |
| `InitialBodyJointPositionQuery(selection=BodySelector(...))` | `torch.Tensor`, full initial articulated position coordinates excluding the base: scalar `(D,)`, tuple `(B, D)`, preserving native multi-DOF defaults |
| `InitialJointPositionQuery(selection=JointSelector(...))` | `(J,)` initial positions of selected single-DOF joints, using `init_key_pose` when configured |
| `JointPositionLimitsQuery(selection=JointSelector(...))` | `(J, 2)` Tensor in selected joint order, columns lower / upper |
| `BodyJointPositionLimitsQuery(selection=BodySelector(...))` | Tensor in body joint-DOF order: scalar `(D, 2)`, tuple `(B, D, 2)`, columns lower / upper |
| `DofPositionLimitsQuery()` | `(D, 2)` Tensor in global DOF-position order, columns lower / upper |
| `InitialLinkQuaternionQuery(selection=LinkSelector(...))` | Initial world xyzw quaternions: `(4,)` for a str selection, `(L, 4)` for a tuple selection |
| `InitialDofPositionQuery()` | native canonical initial position coordinates, without configured robot key-pose overlays |

Automatic model-input binding in numerical terms accepts Tensor or valid kernel-data results
(such as `HeightFieldGrid`), not arbitrary Python objects. Keep structural metadata in
configuration factories to assemble routes, Tensors, or kernel-data; do not pass it to numerical callbacks.
Consumers obtain facts through `backend.compile_model(queries: Iterable[ModelQuery])`
and read each declared result with `query.resolve(model, context="task setup")`, not by indexing
the model result storage. This method
accepts, for example, a tuple of declarations. Results are keyed by the original declarations; equal
declarations share results. Model results deduplicate by declaration value and each distinct declaration compiles once; static
arguments such as `key_pose` are declaration fields, so different declarations do not merge.
`KinematicTreeQuery(selection=BodySelector(...))` returns the tree MotrixSim compiled on the simulation device.
Use `tree.to(device)` to work on another device without modifying the compiled tree.
Model Query `.resolve(model, context=...)` only looks up that precompiled value. Typed compiler hooks return facts directly,
without a string-keyed result table. An empty query tuple extracts no numerical facts and runs no FK.
Initial world-pose Queries share a lazily computed initial FK snapshot within each compilation.
With native defaults, selected single-DOF position and limit Queries validate only selected joints,
not unrelated multi-DOF joints. Configured named key poses still require scalar coverage of the whole
body joint list; use native full body coordinates rather than that pose format for multi-DOF defaults.
`JointValuesBinding` from `sim.input` uses `entity_map` to order locally configured scalars by the selected joints.
It creates a float32 tensor of shape `(J,)` on the default device active at binding time.
This requires no pose query or numerical compilation by the backend. Do not pass engine names back as local selector names.

### Static terrain height

Rewards that need terrain height declare a model Query directly in `params`. For example, the built-in
walk feet-phase reward uses:

```python
from motrix_env_core.sim.model import TerrainHeightQuery
from motrix_env_core.sim.selection.geom import GeomSelector

terrain_params = {"heightfield": TerrainHeightQuery(selection=GeomSelector(entity=None, names="floor"))}
```

`TerrainHeightQuery(selection=GeomSelector(entity=None, names=name: str))` implements `ModelQuery`, inheriting `SimModelDeclaration[HeightFieldGrid]`.
The model configuration selects the ground geom; the backend automatically identifies a horizontal
plane or world-aligned height field, without a terrain-type bool or another Input wrapper.
Annotate the numerical parameter as `motrix_env_core.sim.terrain.HeightFieldGrid` and use
`heightfield_lookup(grid, x, y)` from the same module; do not read `ctx.model`.
The grid is a read-only sim model fact without an environment axis. Samples, origin, spacing, and
z offset are shared float64 Tensors; horizontal flat ground uses a constant height, and lookup
also returns float64.

Current MotrixSim support is limited to static root terrain: coordinates use the geom's `local_pose`
without composing parent-link world transforms. Planes must be horizontal (rotation about z is allowed),
and height fields require identity local rotation. Tilted planes, arbitrarily rotated height fields,
and terrain with additional parent transforms are not supported for height queries.
`motrix_envs.locomotion.humanoid.cfg.make_humanoid_walk_cfg` returns a complete `HumanoidVelocityTrackingManagerEnvCfg`
with six config dictionaries: `commands`, `actions`, `observations`, `rewards`, `terminations`, and `events`.
Robot presets adjust only their differences.
Walk's task-config factory `make_walk_events_cfg(robot, *, ground_geom, spawn_xy_range, randomization)`
assembles independent events. The `humanoid_state` function `reset_walk_state` explicitly receives
`initial_position`, `initial_quaternion`, `default_joint_position`, `heightfield`, `spawn_xy_range`,
and `writes`; `heightfield` directly binds the same `TerrainHeightQuery`. The state event declares
only six Writes: base position, quaternion, linear and angular velocity, and joint position and velocity.
It does not receive a complete parameter bundle.
`default_joint_position` binds `joints.default_position` (`InitialJointPositionQuery`), reading the
configured initial joint positions, not the named `"default"` key pose used by action offsets.

`make_walk_events_cfg` returns an event dictionary; use `cfg.event_cfgs()` to access event configs by name.
Its entries `randomize_kp`, `randomize_damping`, `randomize_friction`,
`randomize_link_mass`, `randomize_base_mass`, and `randomize_base_com` each bind only their required
nominal values, sampling ranges, and outputs. Add an optional `push` event separately. Disabled or degenerate
ranges declare neither the corresponding event nor its Write. kp/damping retain the whole-scene actuator
axis. Multiplicative non-base mass scaling and additive base mass offsets use non-overlapping writes;
COM randomization writes only the base. `LinkMassQuery(selection=LinkSelector(...))` provides
only selected links' nominal mass facts, without randomization policy or a separate body scope.
The Query and Write reuse the same `LinkSelector`: a str returns a scalar Tensor and a tuple
retains the `(L,)` axis; explicit `entity=None` uses exact engine names. Ordinary task factories only assemble declarations. Numerical functions
do not call the resolver or rely on initialization hooks or a replacement parameter bundle.

## Registration and variants

- **Register the config before the environment class**. Use `ManagerBasedRLEnv` or `DirectRLEnv` for training. For controller validation, you can register `ManagerBasedEnv` and let the experiment loop manage task boundaries.
- The first docstring line and the `zh_CN:` line serve as the environment's English and
  Chinese descriptions.
- Multiple presets of one environment are derived through config factories: a variant
  overrides only what differs from the shared config (for example lowering one reward
  weight).

The built-in `microduck-ball-balance` environment (source under
`motrix_envs/src/motrix_envs/locomotion/ball_balance/microduck.py`) shows the factory
form:

```python
from motrix_robots.microduck import Microduck

from motrix_envs.locomotion.ball_balance.microduck import (
    MicroduckBallBalanceEnvCfg,
    make_ball_balance_cfg,
)


@registry.envcfg("microduck-ball-balance")
def make_microduck_ball_balance_cfg() -> MicroduckBallBalanceEnvCfg:
    """Balance on top of a basketball with Microduck.

    zh_CN: 让 Microduck 双脚站在篮球上并保持平衡。
    """
    return make_ball_balance_cfg(Microduck())


registry.env("microduck-ball-balance")(ManagerBasedRLEnv)
```

Once registered, preview it with `mxlab view env=<name>` and start training
by creating a Task as described in [Task Configuration](../training/task_config.md).
