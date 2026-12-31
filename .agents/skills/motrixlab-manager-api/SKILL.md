---
name: motrixlab-manager-api
description: Use when designing, implementing, migrating, refactoring, or reviewing reinforcement learning tasks, environments, and MDP terms with the MotrixLab Manager API. Applies to external projects that depend on MotrixLab and to tasks in the MotrixLab repository.
---

# Build tasks with the MotrixLab Manager API

Express task structure and dependencies in configuration. Reuse existing Manager capabilities and let the framework handle initialization, scheduling, history, and automatic resets. Preserve the requested behavior and interfaces during migrations. When the task objective changes, evaluate it with independent metrics.

## Establish the project and task contract

- Check the MotrixLab version or revision used by the target project. Use its installed APIs, package layout, and registration conventions. The linked upstream documents describe the main branch. For a pinned dependency, check the matching revision when details differ.
- For a focused change or review, start from the registered environment configuration. Trace the affected terms, their inputs and outputs, when they run, and who consumes their results.
- For a new task, establish what the policy can observe, what each action means, coordinate frames, units, control period, initial state distribution, and success and failure conditions. Keep training-only information out of policy inputs.
- Choose metrics that reflect the objective. Specify the measurement window and reduction. For example, reaching a target once does not establish that the policy can hold it.
- When reusing a policy, preserve action order and scale, observation layout, history, and preprocessing. Explain how changes to rewards, reset distributions, or physics affect comparisons.

## Configure and register the environment

For RL tasks, define a `ManagerBasedRLEnvCfg` subclass with `@configclass`, or provide a zero-argument factory with a concrete return annotation. Register the configuration with `@registry.envcfg(name)` before registering the runtime with `registry.env(name)(ManagerBasedRLEnv)`. For control or validation without episodes, pair `ManagerBasedEnvCfg` with `ManagerBasedEnv`.

In an external project, keep task code and shared MDP functions in the project's own packages. For automatic discovery by `mxlab`, expose a zero-argument registration callback through the installed package's `motrix_env_core.envs` entry point group. Reuse the project's existing callback when available. [Environment discovery](https://github.com/Motphys/MotrixLab/blob/main/motrix_env_core/README.md#environment-discovery) is independent of [Hydra training preset discovery](https://github.com/Motphys/MotrixLab/blob/main/motrix_rl/README.md#external-project-integration). For training, the CLI looks in `./configs` from the working directory or uses an explicit `--config-dir`.

- Configure the scene, control period, at least one action term, and named observation groups. RL tasks require a `policy` group. Check that `sim.dt * sim_substeps` matches `ctrl_dt` so rounding does not change the effective control period.
- Use ordered mappings or typed configuration groups for layouts. Pass shared parameters explicitly. Derive variants from a complete configuration and override only the differences, preserving unrelated events and caller overrides.
- Configure observation noise, clipping, scaling, and history on the terms. Noise takes effect only when the group sets `enable_corruption=True` (default `False`). When group `history_length` is set to a value other than `None`, both group `history_length` and `flatten_history_dim` override the per-term settings.
- Keep dependencies and tunable parameters in environment configuration, computations in numerical functions, and algorithm and network settings in RL configuration.

## Choose where MDP logic belongs

1. **Framework capabilities.** Check the target version's `motrix_env_core.mdp`, `motrix_env_core.rl.mdp`, and built-in Manager terms. Bind an existing function directly when its inputs, shapes, frames, units, reductions, and execution phase match. A pure contact predicate can serve as both a metric and a termination condition. Its registration determines whether it ends an episode.
2. **Shared project code.** Put computations used by multiple tasks in an existing shared module. If needed, organize new modules by responsibility under `common/mdp`. Keep the construction, update, reset, and access of shared state together.
3. **Task-specific logic.** Keep specialized control, geometry, sampling constraints, and reward gates local to the task. If only part of a formula is shared, extract that tensor computation and retain each task's bindings and gates. Avoid pass-through wrappers, imports between tasks, and branches on task names.

Test boundary inputs before merging terms. Different body-height checks can share a height predicate with separate position bindings, thresholds, and descriptive termination names. A component-wise limit and a vector-norm limit can disagree even when their output shapes match.

## Split terms by meaning

- Register quantities and behaviors separately when they need independent configuration, replacement, logging, or validation. Extracting a helper alone does not create a Manager term.
- Register observations such as joint positions, joint velocities, relative targets, and previous actions in the order the policy expects. Keep jointly encoded features together. A vector rarely needs a separate term for each axis.

> [!NOTE]
> **Splitting observations with history can reorder features without changing the input width.** With `flatten_history_dim=True`, the Manager flattens each term's history before concatenating terms. Given frames `[1, 10]` and `[2, 20]`, one term produces `[1, 10, 2, 20]`. Two single-feature terms produce `[1, 2, 10, 20]`.
> To preserve an existing policy's inputs, compare values element by element across distinct frames and check the history metadata in `observation_spec`. Keep the original combined term if splitting would break the layout.

- Split independently weighted objectives. For example, register `g × x` and `g × y` with weights `a` and `b` for `g × (a × x + b × y)`. Preserve shared gates and multiplicative relationships.
- Split terminations by cause, metrics by measurement and reduction, events by trigger and write responsibility, and actions by control semantics and actuator group. Keep synchronized sampling and coordinated writes together. Avoid multiple writers for the same target.
- Let the framework share reads and compile batched operations. Measure repeated computation before caching derived values or merging tightly coupled terms.

## Assign ownership of state

| Requirement | Preferred implementation |
| --- | --- |
| Stateless observation, reward, termination, or metric | Bind `params` explicitly on `FuncObservationCfg`, `FuncRewardCfg`, `FuncTerminationCfg`, or `FuncMetricCfg` |
| Randomization, reset, or state update at an existing phase | Use `FuncEventCfg` with an explicit trigger mode and write targets |
| Conversion from policy actions to actuator requests | Reuse an Action or implement `ActionCfg` and `ActionTerm` for new processing logic |
| Target with its own sampling, progression, and reset rules | Build the complete runtime in the Command configuration. Separate updates for the current step from advancing the next target |
| Persistent state private to one term | Use that term's stateful runtime, update owned tensors in place, and reset them at the appropriate boundary |
| Task data shared across terms | Construct it per environment instance with `SharedDataCfg`. Identify the writer, update phase, and reset scope |

New episodes fill observation history with the first frame. A simulator-only reset preserves history. Read raw policy actions through the action term's `current()`, `previous()`, or `history(offset)`, with offsets in control steps. Before computing action changes or control costs, decide whether to compare raw actions, processed requests, or applied targets. Actuator configuration owns [target delays](https://github.com/Motphys/MotrixLab/blob/main/wiki/design/manager/actuator-delay.md).

For example, a boolean metric with `mean` measures the fraction of steps on target. If success and reward both depend on consecutive time on target, use a shared counter per row. Update it from the current snapshot in `post_physics`, clear it when the condition fails, and clear only selected rows in `episode_reset`. Terminations, rewards, and metrics can read the same counter. If the predicate needs command data updated later in the step, move the calculation to a phase where that data is current.

## Declare simulation dependencies and batch computations

- Select targets with Selectors, obtain compile-time facts through model Queries or Inputs, read the latest refreshed snapshot through live Queries, and declare outputs with Writes. Use local names within entities. Distinguish read-only nominal values from randomized effective values. See [selection and binding rules](https://github.com/Motphys/MotrixLab/blob/main/wiki/design/manager/typed-sim-inputs.md).
- Declare model dependencies before compilation through functional parameters or `ActionCfg.simbinding`. Commands declare live reads only. Let the framework resolve and bind dependencies. Keep `ctx.model`, manual `resolve()` calls, and simulator handles out of MDP code and term factories.
- Use concrete types for KernelData leaves. If a configuration accepts scalars or per-channel vectors, normalize them to a `torch.Tensor` on the target device during construction. The framework rejects union annotations such as `float | torch.Tensor` on leaf fields.
- Annotate numerical callback arguments and return types. Process the full batch with Torch. Observation terms return `(N, D)`. Rewards, metrics, and terminations return `(N,)`, with boolean termination masks. Use `ManagerContext` for shared terms and `RLManagerContext` for callbacks that need episode data. Read `observation_spec` and the RL environment’s `state` after the initial full `env.reset()`.
- Treat borrowed actions and inputs as read-only. In Action `process`, fill every declared Write in place and leave the binding map intact. Avoid loops over environments, per-step constant construction, device-to-host scalar reads, and data-dependent Python branches.

## Schedule logic around data availability

In RL environments, the Manager runs due `interval` events, processes actions, and runs `step` events before physics. After physics and snapshot refresh, it runs `post_physics`, updates commands, evaluates terminations, updates and evaluates rewards, samples metrics, and advances commands. Observations are published after automatic resets, so a completed row may already show the next episode. See the [Manager runtime sequence](https://github.com/Motphys/MotrixLab/blob/main/wiki/design/manager/runtime.md).

- Termination conditions are independent. Task endings set `terminated` and external time limits set `truncated`. Both can be true. To truncate at the episode limit, configure the duration and register `FuncTerminationCfg(func=time_out, time_out=True)`.
- Use `episode_reset` for episode state. After Command resets, `sim_reset` writes simulator initial conditions, including rows that only reset the simulator. Those rows retain the episode clock and action history. Neither `episode_reset` nor `post_physics` declares simulator Writes.
- During reset, context and live reads retain all N rows. Use the K original indices in `env_ids` to gather inputs and update owned full-batch state. Simulator Writes already have K compact rows. For `env_ids=[4, 1]`, fill output rows 0 and 1 for environments 4 and 1 respectively. Do not index the output a second time with `env_ids`.

## Separate rewards from task metrics

- Use independent metrics and trajectories to check whether high rewards correspond to success. Specify rewards on success, failure, and timeout steps. Ordinary termination does not automatically zero the reward.
- The Manager accumulates `raw value × weight × ctrl_dt`. Distinguish rates from one-time event rewards when choosing weights. Check cumulative scale after changing the control period and avoid applying the time factor twice.
- For boolean samples in `FuncMetricCfg`, `mean` measures the fraction of qualifying steps, `max` records whether the condition ever held, `last` records the final state, and `sum` counts qualifying steps. To count events, emit a single true sample per occurrence. Metrics have no reward weight or time factor. Aggregate completed episodes using totals and counts so unequal batch sizes receive the correct weight.

## Check behavioral equivalence during migration or refactoring

- For behavior that must stay equivalent, capture the resolved configuration and a replayable baseline before editing. Check registration names, input order, action routing, event order, and random sampling order across affected variants. Update imports and parameter access in configurations, tests, and visualization tools.
- Fix the initial state, seed, and action sequence. Compare observation slices, actual actuator writes, reward contributions and totals, metrics, both ending flags, and episode steps. Clone borrowed tensors before retaining them across steps. Sum split rewards by original objective. If floating-point evaluation order changes, report the maximum deviation and check decisions near thresholds.
- When policy compatibility matters and a checkpoint is available, evaluate the same policy from identical initial states. Trace differences back to the first divergent step.

## Match validation to the request

Choose checks that support the requested change or claim. Report what ran, the results, and remaining gaps.

- **Review.** Trace inputs, writes, and state changes from the registered configuration. Prioritize changed objectives, policy incompatibilities, and state leaking between rows. Provide a minimal reproduction when useful.
- **Term changes.** Check inputs, outputs, boundary cases, registration, and execution phase. For rewards, verify weighted contributions, ending steps, and independent metrics. For compiled paths, check first and steady-state calls for graph breaks and repeated compilation.
- **New environments or lifecycle changes.** Run a real reset and a multi-step rollout. Check layouts, action routing, target progression, timeouts, and automatic resets. Exercise partial resets with different counts of noncontiguous rows and simulator-only resets where applicable. Check persistent state on unselected rows while allowing full-batch observation resampling.
- **Migration or refactoring.** Replay the affected behavior as described above and list intentional changes separately.
- **Learning quality.** When assessing learning outcomes, use matched evaluation distributions, budgets, independent metrics, and multiple training seeds. A short training run establishes only that the pipeline works.
- **Performance.** If the project's CLI supports it, use `mxlab bench env.step --env <name> --num-envs <count> --breakdown` to locate environment costs. For end-to-end training performance, use the `optimize-motrixlab-training` skill when available.
