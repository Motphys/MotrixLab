# Adding a WBT Training Task

To add a WBT task, reuse `ManagerBasedRLEnv` and define the task in a complete `WbtEnvCfg`. Adding a motion for an existing robot normally requires a motion
file, an environment-config factory, Env registration, and matching Hydra Training Tasks. It does not require a copy of the
environment implementation. This chapter adds G1 motion `dance1_subject1.npz` as Env ID
`g1-wbt-dance1-subject1`.

## 1. Define the complete environment config

Call the target robot’s WBT factory to construct a complete config. Edit
`motrix_envs/src/motrix_envs/locomotion/wbt/g1/dance.py`:

```python
from motrix_env_core import registry
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv

from motrix_envs.locomotion.wbt.cfg import WbtEnvCfg
from motrix_envs.locomotion.wbt.g1.common import MOTION_DIR, make_g1_wbt_cfg


@registry.envcfg("g1-wbt-dance1-subject1")
def make_g129dof_wbt_dance1_subject1_cfg() -> WbtEnvCfg:
    return make_g1_wbt_cfg(motion_files=(str(MOTION_DIR / "dance1_subject1.npz"),))
```

`make_g1_wbt_cfg` returns a complete `WbtEnvCfg` with the G1 scene, tracked bodies, reference body, actions,
observations, rewards, terminations, and `sim_reset` events. For a new motion with the same robot and tracking semantics,
pass different `motion_files`; there is no need to copy `ManagerBasedRLEnv`.

## 2. Prepare and replay the motion

Place a file that follows the [Motion File Format](motion_format.md) at the path referenced by the factory:

```text
motrix_envs/src/motrix_envs/locomotion/wbt/assets/motion/g1/dance1_subject1.npz
```

Built-in WBT uses `ctrl_dt=0.02` s, so convert this motion to 50 FPS. Run kinematic replay before registering the training
entry point:

```bash
python scripts/motion/replay.py \
  --robot g1-29dof \
  --motion motrix_envs/src/motrix_envs/locomotion/wbt/assets/motion/g1/dance1_subject1.npz
```

Continue to physical training only after the root trajectory, joint directions, limb mapping, and complete clip are correct.
Replay does not use WBT rewards or termination, so it separates data problems from control problems.

## 3. Confirm configuration ownership

Reuse the robot factory for a new motion on the same robot. `RobotCfg` owns model assets, default poses, and physical
limits; the task factory selects reference motions and tracking semantics and assembles the config dictionaries in `WbtEnvCfg`:

| Config | Responsibility |
| --- | --- |
| `scene.objs.robot` | Robot assets, default key pose, base link, joint/actuator position ranges, and physical `force_range` |
| `commands["motion"].motion_files` | Ordered MotrixLab Motion NPZ file/directory list |
| `commands["motion"].tracked_body_names` | Links used by relative body-pose and velocity rewards |
| `commands["motion"].reference_body_name` | Link used for global reference pose and local alignment |
| `actions["joint_position"].action_scale` | Base scale from policy action to position target |
| `actions["joint_position"].action_scales_by_effort_limit_over_p_gain` | Whether to derive each position-target scale from actuator `force_range` and `kp` |
| `rewards` | Each term’s `weight` and `params`: error-kernel widths, soft joint range, contact selection, and other settings |
| `terminations` | Reference-height/orientation and key-body height-error thresholds and body selection |
| `observations["policy"].terms` | Each Actor observation term’s `noise`; the group’s `enable_corruption` enables it |
| `events` | Initial-state perturbations controlled by `params["noise"]` on the corresponding `sim_reset` events |
| `commands["motion"].sampling_mode` | Motion start-frame sampling strategy; `"adaptive"` uses the failure-frame curriculum |

Physical actuator force limits belong to RobotCfg/MJCF and are not duplicated in WBT config. When
`action_scales_by_effort_limit_over_p_gain` is enabled, every position actuator must define `force_range`; WBT derives its
effort as the largest absolute endpoint and uses it for position-target scaling. When disabled, WBT uses the scalar
`action_scale` without reading the force range.

The existing robot factories all return `WbtEnvCfg` and accept the keyword-only argument `motion_files=()`:

- G1: `motrix_envs.locomotion.wbt.g1.common.make_g1_wbt_cfg`
- Dex-EVT: `motrix_envs.locomotion.wbt.dex_evt.make_dex_evt_wbt_cfg`
- K1: `motrix_envs.locomotion.wbt.k1.make_k1_wbt_cfg`

For a new robot or different tracking semantics, assemble the complete task with
`motrix_envs.locomotion.wbt.cfg.make_wbt_env_cfg`:

```python
from motrix_envs.locomotion.wbt.cfg import make_wbt_env_cfg

cfg = make_wbt_env_cfg(
    robot,
    tracked_body_names=tracked_body_names,
    reference_body_name=reference_body_name,
    motion_files=motion_files,
    bad_body_names=bad_body_names,
    exclude_contact_links=exclude_contact_links,
)
```

Here `robot` is the target `RobotCfg`, and `tracked_body_names` is an ordered tuple of tracked link names
that includes the robot base link and `reference_body_name`. `bad_body_names` selects tracked links for height-error checks;
`exclude_contact_links` excludes links allowed to contact. The tuple arguments `motion_files`, `bad_body_names`, and
`exclude_contact_links` each default to `()`. The factory populates `commands`, `actions`, `observations`, `rewards`,
`terminations`, and `events`; then adjust individual terms as needed for the task.

## 4. Bind the shared environment implementation

Bind the Env ID to the shared implementation in the same `g1/dance.py` module:

```python
registry.env("g1-wbt-dance1-subject1")(ManagerBasedRLEnv)
```

The `motrix_envs.locomotion.wbt` package already imports this module, so the built-in registration callback includes it.
For a standalone package, follow [Environment registration](../../tutorial/building_envs/direct_env.md#environment-registration).
The `envcfg` and `env` names must match exactly.

## 5. Add Training Tasks

Create `configs/task/g1-wbt-dance1-subject1/motrix.fastsac.yaml`:

```yaml
# @package _global_
defaults:
    - /algo_base@algo: motrix.fastsac
    - _self_
task:
    env: g1-wbt-dance1-subject1
    rllib: motrix
    algo: fastsac
num_envs: 2048
play_num_envs: 16
seed: 1
checkpoint:
    interval: 1000
algo:
    asynchronous: true
    agent:
        num_updates: 4
        policy_frequency: 2
        gamma: 0.99
        tau: 0.05
        target_entropy_ratio: 0.5
        num_atoms: 501
    trainer:
        num_learning_iterations: 40000
        async_options:
            utd_mode: strict
```

Asynchronous collector/learner execution is the default. Set `algo.asynchronous: false` for synchronous execution. The same
`motrix.fastsac` Task, algorithm configuration, and checkpoint format serve both topologies. Copy an existing WBT Training
Task for the same robot first, and tune algorithm hyperparameters only after the baseline trains reliably.

## 6. Validate training and playback

Use a small smoke test for Hydra composition, registry creation, tensor shapes, and the training path:

```bash
mxlab train task=g1-wbt-dance1-subject1/motrix.fastsac \
  algo.asynchronous=true num_envs=64 algo.trainer.num_learning_iterations=100
```

Check for missing motion, joint, or body names; systematic NaNs, joint-limit violations, or immediate bad-tracking after
reset; and verify that `state.reward_terms` and `state.metrics` reach the logs. Then start the default training run:

```bash
mxlab train task=g1-wbt-dance1-subject1/motrix.fastsac algo.asynchronous=true
```

After training creates a metadata-backed run, play the policy:

```bash
mxlab play env=g1-wbt-dance1-subject1 num_envs=16
```

Play mode starts at frame 0, disables reset noise and adaptive sampling, and restarts from the beginning at the clip end. A
separate play environment is not required.

## Acceptance checklist

-   The motion passes schema loading and target-robot kinematic replay, with `fps == 1 / ctrl_dt`.
-   `envcfg`, `env`, and Training Tasks use the same Env ID.
-   Registry discovery invokes the installed callback and reaches the new config and environment registrations.
-   Hydra discovers the `motrix.fastsac` Training Task, and `algo.asynchronous` selects either execution topology.
-   Small-scale observation, action, reward, terminated, and truncated shapes are correct.
-   Resets do not systematically produce NaNs, hard-limit violations, or immediate bad tracking.
-   Reward, termination, and adaptive-sampling metrics reach the logs.
-   `mxlab play` discovers the run and plays the policy from frame 0 through the complete clip.
-   The new motion includes source and license information and is managed through Git LFS.
