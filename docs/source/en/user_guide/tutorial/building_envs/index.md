# Building Environments Overview

Use the same scene and action configuration to test a controller or train a policy. Choose the environment class by the result you need from each step.

## Anatomy of an environment

To create an environment by name, register two parts under the same ID.

- **Config class**: a `@configclass` data class declaring the scene, simulation
  parameters, and task parameters, registered via `@registry.envcfg("name")`;
- **Environment class**: implements the task logic, registered via
  `@registry.env("name")`.

A zero-argument factory with a return type annotation can also supply the config. Installed environment packages are discovered automatically. See [Environment registration](direct_env.md#environment-registration).

## Testing a controller

From the repository root, run `python examples/go2_policy_control.py` to drive Go2 in MotrixSim.
Hold W to walk forward and release it to stop. The terminal shows the target and measured velocities.

The example builds `ManagerBasedEnv` directly from a configuration without registering an environment ID.
The following snippet uses the same single-environment ONNX policy. Run it from the repository root to
measure the first step’s planar velocity error in m/s. Save the target before stepping and compare it
with the measured body velocity after the step.

```python
import torch

from motrix_deploy.artifact import read_artifact
from motrix_deploy.policy.torch_adapter import load_onnx_inference
from motrix_env_core.control import ControlLoop
from motrix_env_core.controller import PolicyController
from motrix_env_core.manager.env import ManagerBasedEnv
from motrix_envs.locomotion.quadruped.walk.go2 import make_go2_control_cfg

infer = load_onnx_inference(read_artifact("artifacts/go2-walk-flat.deploy"))
env = ManagerBasedEnv(make_go2_control_cfg(), num_envs=1, backend="motrixsim")
loop = ControlLoop(env, PolicyController(infer=infer), control_groups=("policy",))
with env.device_context():
    obs = loop.reset()
    target_xy = obs["target"][:, :2].clone()
    next_obs = loop.step()
    actual_xy = next_obs["truth"][:, :2]
    print(torch.linalg.vector_norm(target_xy - actual_xy, dim=1).item())
```

Both `loop.reset()` and `loop.step()` return a full batch of `EnvObs` with all the groups the task defines.
`control_groups=("policy",)` limits only what the controller receives. You can still read `target` and `truth` to compute the error.
Use `clone()` to save the current target because the next step or reset may reuse the observation buffers.

With `ManagerBasedEnv`, you decide when to reset or stop. Other controllers can use different groups, so tasks can omit `policy`.
Omit rewards, terminations, episode metrics and episode reset events from the configuration.
`loop.reset(env_ids)` resets the task and controller state only for the selected rows.
Simulator-only resets preserve controller state and return observations of the restored scene. Disable these requests to inspect the original physical endpoint.

## Lifecycle overview

For training, import `DirectRLEnv` and `DirectRLEnvCfg` from `motrix_env_core.rl.direct`, or `ManagerBasedRLEnv` and `ManagerBasedRLEnvCfg` from `motrix_env_core.rl.manager.env`.
The latter extends `ManagerBasedEnvCfg` with rewards, terminations and episode metrics. Both workflows require a `policy` observation group.
Both `reset()` and `step(actions)` return an `ArrayEnvState`. Calling `step` first triggers a full reset.
Subsequent calls to `reset(env_ids)` start new episodes only for the selected rows and return the full batch.
Direct preserves other rows’ observation histories. Manager appends one frame for those rows on a nonempty partial reset.
Resets preserve the global control step count `env.common_steps`.

The diagram shows one RL control step.

```{image} /_static/images/tutorial/env-lifecycle-light.svg
:alt: ArrayRLEnv single control step pipeline: apply_action, physics_step, compute_transition, truncation check, auto-reset, compute_observation
:class: only-light
```

```{image} /_static/images/tutorial/env-lifecycle-dark.svg
:alt: ArrayRLEnv single control step pipeline: apply_action, physics_step, compute_transition, truncation check, auto-reset, compute_observation
:class: only-dark
```

Every stage is orchestrated by the `ArrayRLEnv` base class; environment implementations only fill in
hooks and must not re-implement the lifecycle. Semantics:

- `terminated` marks episode-ending conditions such as task failure; `truncated` marks
  the time limit;
- environments that are done are reset automatically at the end of each step, and
  observations are recomputed after the reset.

Who implements each stage in the two workflows: DirectRLEnv hook by hook in
[Writing DirectRLEnv Environments](direct_env.md#lifecycle), and ManagerBasedRLEnv driven by the config
groups in [Writing ManagerBasedRLEnv Environments](manager_env.md#lifecycle).


## Choosing between the two workflows

MotrixLab provides two RL workflows; the difference is where the task logic
lives:

| Aspect      | DirectRLEnv (direct workflow)            | ManagerBasedRLEnv (manager workflow)                        |
| ----------- | -------------------------------------- | ---------------------------------------------------- |
| Config base | `DirectRLEnvCfg`                         | `ManagerBasedRLEnvCfg`                                 |
| Task logic  | Hand-written inside environment hooks  | Declared per term in config; compiled into a kernel  |
| Rewards     | Hand-written array math in `compute_transition` | `rewards` / `terminations` config groups    |
| Observations| Hand-written assembly in `compute_observation`  | Named `observations` config groups (`policy`, optional `value`, task-specific groups) |
| Reset logic | Hand-written `_reset_idx(env_ids)` override | `episode_reset` events, command reset hooks, and `sim_reset` events |
| Typical use | Simple or highly customized tasks     | Compositional tasks such as locomotion               |

For a simple task whose logic fits on one screen, the direct workflow is the least
ceremony; once reward, observation, and termination terms multiply and need reuse across
environments, the manager workflow's declarative composition is easier to maintain.


## Rewards and terminations

The two workflows only differ in how rewards are **written**, not in how to design them:

- DirectRLEnv hand-writes the reward array math in `compute_transition`; ManagerBasedRLEnv
  declares terms in the `rewards` config group and computes the total as `ctrl_dt * sum(weight * term_value)`.
  Terminations work the same way, as the `terminated` mask in `compute_transition` or
  the `terminations` config group.
- Design guidance: let each reward term own one clear objective; prefer smooth
  functions (for example exponential decay) over hard thresholds; keep weights in
  config so terms can be tuned one by one; check for reward loopholes that allow high
  reward without the intended behavior.

For concrete examples, see the built-in environments and the rewards-and-terminations
section of [Writing ManagerBasedRLEnv Environments](manager_env.md).


## Reading path

1. [Writing DirectRLEnv Environments](direct_env.md): understand the environment skeleton
   from a minimal example;
2. [Writing ManagerBasedRLEnv Environments](manager_env.md): switch to the manager workflow
   when you need declarative composition;
3. [SceneCfg: Setting Up the Physics Scene](scene.md): model files and simulation
   parameters in detail;
4. [Procedural Terrain Generation](terrain.md): height-field terrain from declarative
   generators;
5. [SimBackend: Decoupling from the Simulator](sim_backend.md): the environment–simulator
   boundary, backend selection and integration.

```{toctree}
:hidden:

direct_env
manager_env
scene
terrain
sim_backend
```
