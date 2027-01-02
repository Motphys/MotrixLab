# Generic Quadruped Velocity-Tracking Environment

`QuadrupedWalkCfg` declares MotrixLab's generic quadruped velocity-tracking task for standard `ManagerBasedRLEnv`.
The shared task provides body-frame `[vx, vy, yaw_rate]` commands, a diagonal-trot reference, action and observation construction,
rewards, termination, and reset. The implementation is independent of a concrete robot model. Default command declarations
use 12 joints; other counts require explicit command-state dimensions, selectors, and model-specific reward declarations,
as described in [Add a Robot Task](quadruped_velocity_tracking/adding_robot.md). A new robot supplies a `QuadrupedRobotCfg`,
the task-required sensors, and a configured `QuadrupedWalkCfg` instance;
the environment implementation does not need to be copied.

## Rough-terrain demos

The following videos replay the `rslrl.ppo` policies for Go1, Go2, and ANYmal-C. Each video shows 16 parallel environments.

::::{grid} 1 1 3 3
:gutter: 2 2 2 2

:::{grid-item-card} Unitree Go1

```{video} /_static/videos/go1-walk-rough.mp4
:poster: /_static/images/poster/go1-walk-rough.jpg
:nocontrols:
:autoplay:
:playsinline:
:muted:
:loop:
:width: 100%
```

:::

:::{grid-item-card} Unitree Go2

```{video} /_static/videos/go2-walk-rough.mp4
:poster: /_static/images/poster/go2-walk-rough.jpg
:nocontrols:
:autoplay:
:playsinline:
:muted:
:loop:
:width: 100%
```

:::

:::{grid-item-card} ANYmal-C

```{video} /_static/videos/anymalc-walk-rough.mp4
:poster: /_static/images/poster/anymalc-walk-rough.jpg
:nocontrols:
:autoplay:
:playsinline:
:muted:
:loop:
:width: 100%
```

:::

::::

```{toctree}
:hidden:
:maxdepth: 1

quadruped_velocity_tracking/adding_robot
quadruped_velocity_tracking/env_design
quadruped_velocity_tracking/config_tuning
quadruped_velocity_tracking/go2_flat_sim2real

```

## Built-in robots

MotrixLab provides flat-ground and procedural rough-height-field configs for the following robots. Every environment ID
registers the same `ManagerBasedRLEnv`, but selects its own complete configuration. Click a training-curve thumbnail to
open the full-size SVG.

:::{div} task-table
| Environment ID | Robot | Terrain | Available training configs | Training curve |
| --- | --- | --- | --- | --- |
| `go1-walk-flat` | Unitree Go1 | Flat ground | `motrix.appo`, `rslrl.ppo`, `skrl.ppo` | — |
| `go1-walk-rough` | Unitree Go1 | Procedural rough height field | `rslrl.ppo`, `skrl.ppo` | <button type="button" class="training-curve-thumbnail" data-training-curve-dialog="go1-walk-rough-curve" aria-label="Enlarge the Unitree Go1 rough-terrain training curve"><img src="../../_static/images/performance/go1-walk-rough.svg" alt="Unitree Go1 rough-terrain RSL-RL PPO training curve" width="180"></button> |
| `go2-walk-flat` | Unitree Go2 | Flat ground | `motrix.fastsac`, `rslrl.ppo`, `skrl.ppo` | — |
| `go2-walk-rough` | Unitree Go2 | Procedural rough height field | `motrix.fastsac`, `rslrl.ppo`, `skrl.ppo` | <button type="button" class="training-curve-thumbnail" data-training-curve-dialog="go2-walk-rough-curve" aria-label="Enlarge the Unitree Go2 rough-terrain training curve"><img src="../../_static/images/performance/go2-walk-rough.svg" alt="Unitree Go2 rough-terrain RSL-RL PPO training curve" width="180"></button> |
| `anymalc-walk-flat` | ANYmal-C | Flat ground | `rslrl.ppo`, `skrl.ppo` | — |
| `anymalc-walk-rough` | ANYmal-C | Procedural rough height field | `rslrl.ppo`, `skrl.ppo` | <button type="button" class="training-curve-thumbnail" data-training-curve-dialog="anymalc-walk-rough-curve" aria-label="Enlarge the ANYmal-C rough-terrain training curve"><img src="../../_static/images/performance/anymalc-walk-rough.svg" alt="ANYmal-C rough-terrain RSL-RL PPO training curve" width="180"></button> |
:::

<dialog id="go1-walk-rough-curve" class="training-curve-dialog" aria-labelledby="go1-walk-rough-curve-caption">
  <button type="button" class="training-curve-dialog-close" data-training-curve-close aria-label="Close training curve">×</button>
  <img src="../../_static/images/performance/go1-walk-rough.svg" alt="Unitree Go1 rough-terrain RSL-RL PPO training curve">
  <p id="go1-walk-rough-curve-caption">Unitree Go1 (<code>go1-walk-rough</code>) training curve</p>
</dialog>

<dialog id="go2-walk-rough-curve" class="training-curve-dialog" aria-labelledby="go2-walk-rough-curve-caption">
  <button type="button" class="training-curve-dialog-close" data-training-curve-close aria-label="Close training curve">×</button>
  <img src="../../_static/images/performance/go2-walk-rough.svg" alt="Unitree Go2 rough-terrain RSL-RL PPO training curve">
  <p id="go2-walk-rough-curve-caption">Unitree Go2 (<code>go2-walk-rough</code>) training curve</p>
</dialog>

<dialog id="anymalc-walk-rough-curve" class="training-curve-dialog" aria-labelledby="anymalc-walk-rough-curve-caption">
  <button type="button" class="training-curve-dialog-close" data-training-curve-close aria-label="Close training curve">×</button>
  <img src="../../_static/images/performance/anymalc-walk-rough.svg" alt="ANYmal-C rough-terrain RSL-RL PPO training curve">
  <p id="anymalc-walk-rough-curve-caption">ANYmal-C (<code>anymalc-walk-rough</code>) training curve</p>
</dialog>

Flat and rough variants register complete configs but share each robot's control, commands, observations, rewards, and randomization;
rough terrain only replaces the floor and sets spawn range to `4 m`. All six presets share 13 reward terms, 6 events,
`dt=0.005 s`, `ctrl_dt=0.02 s`, `solver_iterations=3`, and zero actuator delay.
ANYmal-C retains native assets/actuators, sensor wiring, and size adaptations. See [Task Environment Design](quadruped_velocity_tracking/env_design.md).

Existing curves and videos were produced with an older recipe, including `solver_iterations=1` and different termination thresholds.
They do not establish results for the current unified recipe, which has not yet completed training validation; no convergence,
performance, or deployment-readiness claim follows from those artifacts.

## Commands

Choose an environment ID and one of its training configs from the table, then replace `ENV_ID` and `TRAINING_CONFIG`:

```bash
mxlab view env=ENV_ID num_envs=1
mxlab train task=ENV_ID/TRAINING_CONFIG
mxlab play env=ENV_ID num_envs=16
```

For example, train the Go2 rough-terrain task with RSL-RL PPO:

```bash
mxlab train task=go2-walk-rough/rslrl.ppo
```

`mxlab view` applies random actions and is intended for scene and model inspection. Use `mxlab play` with a trained policy to
inspect the learned gait.
