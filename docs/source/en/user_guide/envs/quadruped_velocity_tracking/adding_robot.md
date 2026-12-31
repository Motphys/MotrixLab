# Add a Robot Task

Create a `QuadrupedWalkCfg(scene=...)` instance in a config function, then directly modify the required Manager declarations.
It already declares complete observation, action, command, reward, event, and termination groups;
there is no need to subclass the task config or copy the environment.

Use the following layout:

```text
motrix_robots/src/motrix_robots/
├── <robot>.py                    # QuadrupedRobotCfg and default key pose
└── assets/<robot>/               # Robot assets reusable across tasks

motrix_envs/src/motrix_envs/locomotion/quadruped/walk/
└── <robot>.py                    # Flat/rough configs and environment registration

configs/task/
├── <robot>-walk-flat/
│   ├── rslrl.ppo.yaml
│   └── skrl.ppo.yaml
└── <robot>-walk-rough/
    ├── rslrl.ppo.yaml
    └── skrl.ppo.yaml
```

## 1. Prepare a `QuadrupedRobotCfg`

If the robot appears in the [built-in robots](../../robots.md#built-in-robots) table, create its config through the
registry:

```python
from motrix_env_core import registry

robot = registry.make_robot_config("go2")
```

Otherwise, follow [Define a new robot](../../robots.md#define-a-new-robot) to add its assets and public `RobotCfg`, then
subclass `QuadrupedRobotCfg`. In addition to the model, base link, and default key pose, declare one contact geom for each
foot in front-left, front-right, rear-left, rear-right order:

```python
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import KeyPoseCfg, MjcfFileCfg
from motrix_robots.quadruped import QuadrupedLegCfg, QuadrupedLegsCfg, QuadrupedRobotCfg


@configclass(kw_only=True)
class MyQuadruped(QuadrupedRobotCfg):
    model: MjcfFileCfg = MjcfFileCfg(file=MY_ROBOT_ASSET_DIR / "robot.xml")
    base_link_name: str = "base"
    legs: QuadrupedLegsCfg = QuadrupedLegsCfg(
        front_left=QuadrupedLegCfg(contact_geom_name="FL_foot"),
        front_right=QuadrupedLegCfg(contact_geom_name="FR_foot"),
        rear_left=QuadrupedLegCfg(contact_geom_name="RL_foot"),
        rear_right=QuadrupedLegCfg(contact_geom_name="RR_foot"),
    )
    key_pose: KeyPoseCfg = KeyPoseCfg(
        joint_names=[...],
        poses={"default": [...]},
    )
```

The four `contact_geom_name` values must be non-empty and unique. `key_pose.poses["default"]` should be a stable standing
pose. Action `ActuatorSelector` and related `JointSelector` declarations must use corresponding policy order. Every actuator must target the corresponding joint and expose a valid control range.

Foot dependencies are composed under `commands["velocity"].feet` as `FootTrackingCfg` from `command.py`,
with `contacts`, `feet_positions`, `world_positions`, `joint_velocity`, `num_joints`, and `contact_force_threshold`.
`commands["velocity"].feet.num_joints` defaults to `12`. For other joint counts, set it to the selected joint count
and check action selectors, default pose, observation bindings, and reset joint bindings together.
The base recipe additionally uses hip indices and 12 actuator-force sensors for its 12-joint layout.
Do not apply those declarations unchanged to other layouts.

After registering the robot config, preview it independently:

```bash
mxlab view robot=<robot-config-id>
```

## 2. Provide task sensors

The shared environment requires these states:

| State                                           | Count and order                                                                 | Purpose                                                 |
| ----------------------------------------------- | ------------------------------------------------------------------------------- | ------------------------------------------------------- |
| Body-frame linear velocity, gyro, and up-vector | One three-dimensional sensor each                                               | Observations, velocity tracking, and tip-over detection |
| Foot position                                   | One three-dimensional sensor for front-left, front-right, rear-left, rear-right | Swing-foot height in a body reference frame             |
| Foot-ground contact                             | One sensor for front-left, front-right, rear-left, rear-right                   | Stance and swing contact rewards                        |

Declare all four contact sensors explicitly in the scene, binding exact engine queries in FL, FR, RL, RR order in
`commands["velocity"].feet.contacts`. Shared defaults use `front_left_contact`, `front_right_contact`, `rear_left_contact`, and
`rear_right_contact`. Force-threshold sensing requires `netforce` with `found`, `force` as its first two channels;
set `commands["velocity"].feet.contact_force_threshold` accordingly. Actuator-force readings likewise require explicit scene
`ActuatorForceSensorCfg` declarations; reward names do not infer resources.

For MJCF sensors use `SensorSelector(names=(robot.resolve_name("gyro"),)).values`; scene-added sensors use exact names,
for example `SensorSelector(names=("upvector",)).values`. There is no local/scene-name fallback.
For missing state, follow `AnymalCWalkSensorsCfg` and add `FrameSensorCfg` declarations to the scene.
Foot `framepos` must reference the body or IMU site. When names differ, update all consumers: observation terms, reward
params, command foot queries, and the tip-over termination query.

## 3. Define the flat-ground environment config

This example shows a config function. `make_scene()` returns a `QuadrupedSceneCfg` containing the robot, floor, and explicit
sensor declarations. It assumes default names and order; otherwise update all consumers as described above.

```python
from motrix_env_core import registry
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_envs.locomotion.quadruped.walk.cfg import QuadrupedWalkCfg, QuadrupedSceneCfg


def make_scene() -> QuadrupedSceneCfg:
    # Declare robot, floor, and the task's exact sensor resources here.
    ...


@registry.envcfg("<robot>-walk-flat")
def make_robot_walk_flat_cfg() -> QuadrupedWalkCfg:
    cfg = QuadrupedWalkCfg(scene=make_scene())
    cfg.actions["joints"].action_scale = 0.25
    cfg.commands["velocity"].feet.num_joints = len(cfg.scene.objs.robot.key_pose.joint_names)
    # Adjust the real queries and groups here for this robot's names and layout.
    return cfg
```

Each config instance has its own declarations. Modify `actions["joints"].action_scale`, `commands["velocity"].velocity`,
observation `terms`, reward `weight` / `params`, reset parameters, and termination terms as needed.
Match the reset term’s `params["initial_position"]` to the standing pose; if `base_height` is enabled, also tune its `target`.
The base config declares 13 rewards, 4 netforce contact sensors, and 12 actuator-force sensors; match these declarations to the new model wiring. Custom physical randomization events are retained by `for_play()`; define their playback behavior explicitly.
Nominal foot-width or COM references belong directly in reward params, not command state.

## 4. Derive the rough-terrain config

Create a base instance in the config function and set its scene with `QuadrupedWalkTerrainSceneAssetsCfg` and
`HFieldTerrainCfg(hfield="terrain", material="mat_ground")`; set the reset term's `spawn_xy_range` as needed.
Built-in flat and rough presets for the same robot share a recipe and differ only in terrain and spawn range.
The built-in height field uses seed `0`, a `64 m × 64 m` area, a `320 × 320` grid, and `0.1 m` height scale.
Retain the `floor` geom for custom terrain or update reward, reset, and contact queries together, then verify spawn height
and body-height rewards.

## 5. Register the shared environment implementation

Bind each environment ID to `ManagerBasedRLEnv` in the same module:

```python
registry.env("<robot>-walk-flat")(ManagerBasedRLEnv)
registry.env("<robot>-walk-rough")(ManagerBasedRLEnv)
```

Include the new module in the built-in registration loading path.
For a standalone package, follow [Environment registration](../../tutorial/building_envs/direct_env.md#environment-registration).
Each `registry.env(...)` ID must exactly match its `@registry.envcfg(...)` ID. Register only the flat ID when no rough
config is provided.

## 6. Add training configs

Create `configs/task/<env-id>/` for every trainable environment. This is the minimal task-selection portion for RSL-RL PPO:

```yaml
defaults:
    - /algo_base@algo: rslrl.ppo
    - _self_
task:
    env: <robot>-walk-flat
    rllib: rslrl
    algo: ppo
num_envs: 1024
play_num_envs: 16
```

An SKRL config selects `/algo_base@algo: skrl.ppo` and sets `task.rllib` to `skrl`. A rough-terrain training config can
inherit the same robot's flat-ground recipe and override only `task.env`.

## 7. Validate

Use this progression:

```bash
mxlab view robot=<robot-config-id>
mxlab view env=<robot>-walk-flat
mxlab view env=<robot>-walk-rough
mxlab train task=<robot>-walk-flat/rslrl.ppo
```

During preview, inspect the default pose, action direction, all four foot contacts, foot-position reference frames, and
rough-terrain spawn height.
