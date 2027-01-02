# Motrix Environment Core

`motrix-env-core` provides backend-neutral APIs for simulation, controller validation and reinforcement learning.
Choose a lifecycle according to what the caller needs from each step.

| Entry point | Use | Result |
| --- | --- | --- |
| `SimApp` | Inspect or manually advance a scene | A rendered frame or a physics step |
| `ManagerBasedEnv` | Run an experiment with an external controller | Named observations in `EnvObs` |
| `ManagerBasedRLEnv`, `DirectRLEnv` | Train or evaluate a policy | `ArrayEnvState` with rewards, termination and truncation |

Use `motrix_env_core.manager.env.ManagerBasedEnvCfg` for controller tests. Both Manager frontends
share the same action, command, event and observation configuration. The RL frontend adds rewards,
terminations and episode metrics through `ManagerBasedRLEnvCfg`.

| Module | Public types |
| --- | --- |
| `motrix_env_core.observations` | `EnvObs`, `ObservationSpec` |
| `motrix_env_core.controller` | `EnvController`, `PolicyController` |
| `motrix_env_core.control` | `ControlLoop` |
| `motrix_env_core.rl.env` | `ArrayRLEnv`, `ArrayEnvState` |
| `motrix_env_core.rl.direct` | `DirectRLEnv`, `DirectRLEnvCfg` |
| `motrix_env_core.rl.manager.env` | `ManagerBasedRLEnv`, `ManagerBasedRLEnvCfg` |
| `motrix_env_core.rl.manager.context` | `RLManagerContext` |

The [Go2 walking example](../examples/go2_policy_control.py) uses `motrix_env_core.control.ControlLoop` to run
an ONNX policy and evaluate velocity tracking in the MotrixSim viewer.
See [Building Environments](../docs/source/en/user_guide/tutorial/building_envs/index.md) for a first step and
[environment layers](../wiki/design/environment-layers.md) for controller and control loop contracts.

The package also provides

- environment configuration, discovery and registration decorators
- scene configuration and the simulator boundary (`motrix_env_core.sim`)
- batched Torch execution and backend-neutral rendering
- [Manager terms](../wiki/design/manager/runtime.md) with shared `ManagerContext` and RL-specific `RLManagerContext`
- framework-level math and reward utilities
- opt-in Manager reset randomization for joint, actuator, inertia and contact parameters,
  including physically realizable inertia sampling; see the
  [parameter randomization design and configuration example](../wiki/design/physics-parameter-randomization.md).

It intentionally contains no built-in tasks, robot models, meshes, textures, or motion data, and no
simulator: importing `motrix_env_core` never imports MotrixSim or MuJoCo. Install `motrix-envs` when
the built-in MotrixLab environments are required.

```python
from motrix_env_core import EnvCfg, SceneCfg, configclass, registry
```

## Environment discovery

Registry queries automatically discover installed environment providers through the
`motrix_env_core.envs` entry-point group. Each package supplies a registration callback that uses the
existing environment decorators; applications need no registration imports. Environment discovery
is independent of training and Hydra Task configuration.

The first query loads all installed providers, not just the provider for the requested Env ID.
Provider dependency and registration errors are reported to the caller.

See [Environment registration](../docs/source/en/user_guide/tutorial/building_envs/direct_env.md#environment-registration)
for the package declaration and registration example shared by direct and manager environments.

## Simulator backends

Simulator bindings live in their own distributions and register through the
`motrix_env.sim_backends` entry-point group:

- [`motrix-env-motrixsim`](../motrix_env_motrixsim) — the MotrixSim backend (live simulation,
  rendering, and the torch-tensor frontend); registered as the default simulator;
- [`motrix-env-mujoco`](../motrix_env_mujoco) — a compile-only MuJoCo backend that lowers
  `SceneCfg` into `mujoco.MjModel` (sim2sim, preview, conversion tools).

Installing a backend package registers it; the registry discovers entry points lazily on first use
and never imports a native simulator until a backend is actually constructed.

Compile-only consumers (viewers, converters, previews) import the backend's scene compiler directly,
for example `from motrix_env_mujoco.compiler import MuJoCoSceneCompiler`.

Requesting a backend whose package is not installed fails loudly with an installation hint, and the
other registered backends remain usable.
