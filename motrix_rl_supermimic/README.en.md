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

For Warp-compatible tasks, set `sim=motrixsim-warp sim_device=cuda:0` during training or playback to run physics on the GPU. When simulation and learning share a GPU, transitions travel through CUDA IPC.

## Connecting your own task

Configure the real environment with [`SuperMimicEnvCfg`](src/motrix_rl_supermimic/env.py). Reuse Manager observation, reward, termination, and reset terms, and declare the physical state that the world model predicts together with its dynamics context. `SuperMimicEnv` records training transitions, so tasks do not need a separate collector implementation.

To run in imagination, the task must also be able to recompute observations, rewards, and soft termination signals from predicted states. These computations must use differentiable tensor operations, without relying on live simulator handles or undeclared sensor outputs. Tasks own their robot kinematics, coordinate conventions, and state encoding; the framework assumes no particular robot layout.

World-state factories return a [`StateTerm`](src/motrix_rl_supermimic/world_state.py), for example `StateTerm(capture_joint, joint_query, representation=EuclideanState(size=2))`: the framework prepares input declarations ahead of time and resolves tensors from the current read mapping on each invocation. The pure capture function returns a tensor without receiving a context. `StateRepresentation` owns only mathematical semantics and may independently declare imagination `views`; reverse bindings are never inferred from capture inputs.

The real environment and imagined task reuse numerical terms but do not share mutable runtime state. Use `for_imagined()` to select the imagination configuration and `for_play()` to express evaluation differences. Tasks that need a residual policy on top of reference actions can provide a base-action module through `reference_action()`.

Set `clamp_policy_actions=True` to enforce the task’s action bounds during imagination, collection and playback. The collector adds exploration noise before clamping and records the action sent to the environment in replay.

For sensor-conditioned policies, set `SuperMimicEnvCfg.perception`. Each storage field names an observation group and declares one frame's shape and replay dtype. The groups used for inference follow policy history. Collection projects them to single frames and transfers only the declared inference fields to the policy device. The task declares simulator queries and implements `capture_rows(sim_views, env_ids)` when its observations require preprocessing. The returned compact rows must use the same transforms and channel order as the published groups.

Use `ImagePerceptionCfg` for channel-first images. For example, an RGB task can set `shape=(48, 64), in_channels=3, input_key="rgb", dtype=torch.uint8`. A denoising task supplies a separate observation group via `target_key`. For lidar, multiple cameras or sensor fusion, implement `PerceptionCfg.build_model()` with a `PerceptionEncoder` that consumes a mapping of named tensors. `PerceptionModel` supports a frozen encoder, a trainable dynamics-only encoder, or custom target encoding and representation gradients. See the [perception interfaces](src/motrix_rl_supermimic/perception.py) and [worked test fixtures](tests/test_perception.py).

Custom policies receive proprioceptive history in `obs_hist` and encoded history in `latent`. A latest-frame policy reads `latent[:, -1]`. Set the code width with `algo.agent.perception_latent_dim` and configure the joint optimizer, latent normalization and reconstruction precision independently under `algo.trainer.perception`. State-derived dynamics features and binary state supervision also work on physical-only tasks.

A minimal task that requires no physics engine is available as a [test example](tests/_supermimic_toy.py). It illustrates task assembly and validation and is not distributed with the runtime package.

## Scope and limitations

- Set `agent.wm_mirror=0` for sensor-conditioned tasks. The mirror extension covers physical state, context and actions.
- **Reference-motion conditioning:** goals are supplied as an observation group. Reference frames currently advance by `+1` per step, and tasks must identify valid imagination starting points.
- **Differentiable task computation:** imagined trajectories run inside the learner. They do not execute the real environment's command progression, resets, or curriculum updates.
- **Training recovery:** checkpoints preserve models, optimizers, and RNG state, but replay, simulation, and task sampling state are reinitialized. Trajectory-exact continuation is not guaranteed.

Environment stepping, automatic resets, and terminal observations follow the [core environment lifecycle](../wiki/design/architecture.md). See the [randomness design](../wiki/design/randomness-and-seeding.md) for seeding and recovery boundaries.
