# Motrix RL SuperMimic

[中文](README.md) | English

`motrix-rl-supermimic` brings SuperMimic-style model-based reinforcement learning to MotrixLab. It learns physical-state dynamics from real simulation rollouts, then optimizes a policy through differentiable imagined trajectories. The package targets tasks such as reference-motion tracking and is under active development.

This package provides the algorithm and training machinery. Task packages define robots, reference motions, rewards, and state representations. Tasks can supply sensor observations alongside physical state. The world model jointly predicts the physical state and a learned sensor representation.

## Installation and usage

The package integrates with MotrixLab's unified CLI through [`motrix-rl-builtin`](../motrix_rl_builtin/README.md), which registers it as `motrix.supermimic`. Installing MotrixLab's builtin component also installs this package; installing this package alone does not register the algorithm with the CLI.

After installing a task package that provides the `g1-supermimic-tracking` environment and its training recipe:

```bash
mxlab train task=g1-supermimic-tracking/motrix.supermimic
```

SuperMimic training requires CUDA. The task package owns the environment registration and training recipe. See the [Motrix RL guide](../motrix_rl/README.md) for shared CLI configuration, run directories, and checkpoint usage.

Training uses asynchronous collection: a collector runs the real environment, while the learner updates the world model, policy, and critic and publishes policy snapshots back to the collector. Model and training settings use [`SuperMimicCfg`](src/motrix_rl_supermimic/config.py); collector settings live under `algo.collector`.

Training registers `last.pt` for resuming a run. With policy averaging enabled, set `algo.trainer.save_ema_policy=true` to save `policy_ema.pt` at the final iteration and use it as the default policy for playback.

For Warp-compatible tasks, set `sim=motrixsim-warp sim_device=cuda:0` during training or playback to run physics on the GPU. When simulation and learning share a GPU, transitions travel through CUDA IPC.

## Connecting your own task

Configure the real environment with [`SuperMimicEnvCfg`](src/motrix_rl_supermimic/env.py). Reuse Manager observation, reward, termination, and reset terms, and declare the physical state that the world model predicts together with its dynamics context. `SuperMimicEnv` records training transitions, so tasks do not need a separate collector implementation.

To run in imagination, the task must also be able to recompute observations, rewards, and soft termination signals from predicted states. These computations must use differentiable tensor operations, without relying on live simulator handles or undeclared sensor outputs. Tasks own their robot kinematics, coordinate conventions, and state encoding; the framework assumes no particular robot layout.

World-state factories return a [`StateTerm`](src/motrix_rl_supermimic/world_state.py), for example `StateTerm(capture_joint, joint_query, representation=EuclideanState(size=2))`: the framework prepares input declarations ahead of time and resolves tensors from the current read mapping on each invocation. The pure capture function returns a tensor without receiving a context. `StateRepresentation` owns only mathematical semantics and may independently declare imagination `views`; reverse bindings are never inferred from capture inputs.

The real environment and imagined task reuse numerical terms but do not share mutable runtime state. Use `for_imagined()` to select the imagination configuration and `for_play()` to express evaluation differences. Tasks that need a residual policy on top of reference actions can provide a base-action module through `reference_action()`.

Tasks can start with proprioception alone. For features such as local terrain heights that can be computed from the current predicted state, provide differentiable functions in [`ImaginationTerm.dynamics_probes`](src/motrix_rl_supermimic/imagination.py). The world model recomputes these inputs in order at every step without storing or predicting them.

Sensor-conditioned tasks connect through `SuperMimicEnvCfg.perception`. The policy uses the current sensor code alongside proprioceptive history. The world model predicts the next code at each step. See the [perception implementation](src/motrix_rl_supermimic/perception.py) and [tests](tests/test_perception.py).

A minimal task that requires no physics engine is available as a [test example](tests/_supermimic_toy.py). It illustrates task assembly and validation and is not distributed with the runtime package.

## Scope and limitations

- Set `agent.wm_mirror=0` for sensor-conditioned tasks. The mirror extension covers physical state, context and actions.
- **Reference-motion conditioning:** goals are supplied as an observation group. Reference frames currently advance by `+1` per step, and tasks must identify valid imagination starting points.
- **Differentiable task computation:** imagined trajectories run inside the learner. They do not execute the real environment's command progression, resets, or curriculum updates.
- **Training recovery:** checkpoints preserve models, optimizers, and RNG state, but replay, simulation, and task sampling state are reinitialized. Trajectory-exact continuation is not guaranteed.

Environment stepping, automatic resets, and terminal observations follow the [core environment lifecycle](../wiki/design/architecture.md). See the [randomness design](../wiki/design/randomness-and-seeding.md) for seeding and recovery boundaries.
