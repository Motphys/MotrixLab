# Training Execution and Result Analysis

This section introduces how to execute reinforcement learning training and how to analyze and use training results. For the layout of training artifacts (the `runs/` directory, `metadata.json`, checkpoints), see [Training Artifacts: the runs Directory and Checkpoint Structure](runs_and_checkpoints.md).

## Prerequisites

Install the runtime environment before training. The root package always installs the SKRL Torch provider and the built-in FastSAC provider; add RSL-RL with `sh install.sh --rslrl`, and add the optional SKRL JAX backend with `sh install.sh --skrl-jax` on Linux. Select CUDA or ROCm with `--gpu` when automatic detection is not suitable, then activate `.venv` as described in the [installation guide](../../getting_started/installation.md).

A Task recipe selects an RL provider, but it does not install that provider. If a Task requires an optional backend that is not installed, provider discovery fails before training starts.

## Start Training

### Selecting a Task

The training entry point requires Hydra's `task=<environment>/<framework>.<algorithm>[.<backend>]` option: the packaged configuration uses a `task: null` placeholder so `--help` works without a Task, but actual training requires an explicit Task. A Task selects the environment, RL provider, runtime settings, and algorithm hyperparameters as one reproducible recipe:

```bash
# Select the Cartpole SKRL PPO Task explicitly
mxlab train task=cartpole/skrl.ppo

# Select another framework or algorithm
mxlab train task=cartpole/rslrl.ppo
mxlab train task=g1-walk-flat/motrix.fastsac
mxlab train task=g1-walk-flat/motrix.fastsac algo.asynchronous=false
```

Built-in RL methods and their training backends:

| Task suffix      | Training backend | Description                                                 |
| ---------------- | ---------------- | ----------------------------------------------------------- |
| `skrl.ppo`       | `jax` / `torch`  | SKRL PPO                                                    |
| `rslrl.ppo`      | `torch`          | RSLRL PPO                                                   |
| `motrix.fastsac` | `torch`          | FastSAC; `algo.asynchronous` selects the execution topology |

Run these commands from the repository root: the CLI discovers `./configs` in the current working directory when it exists, without searching parent directories. Run `mxlab train --help` to list the Tasks available in the current checkout. See [Task Configuration and CLI Overrides](task_config.md) for the Task file layout and override rules.

### Selecting Training and Simulation Backends

```bash
# Override the training backend (auto-selected when task.train_backend is null)
mxlab train task=cartpole/skrl.ppo task.train_backend=jax
mxlab train task=cartpole/skrl.ppo task.train_backend=torch

# Select the simulator for Direct/Manager environments (independent of the training backend)
mxlab train task=g1-wbt-dance/motrix.fastsac sim=motrixsim
```

CartPole uses CPU simulation by default. After installing the Warp backend with `--sim-gpu`, run `mxlab train task=cartpole/skrl.ppo sim=motrixsim-warp` for GPU simulation. In this example, the simulator uses the current CUDA device and SKRL trains on the same GPU by default. On a multi-GPU system, append `sim_device=cuda:1` to select the second GPU.

Playback uses the simulation device recorded at training time by default. Use `mxlab play env=cartpole sim=motrixsim` to switch to CPU simulation or `mxlab view env=cartpole sim=motrixsim-warp` to inspect the GPU environment.

### Training Scale and Random Seed

```bash
# Number of parallel environments
mxlab train task=cartpole/skrl.ppo num_envs=1024

# Fixed random seed (reproducible) / choose a random seed at runtime
mxlab train task=cartpole/skrl.ppo seed=42
mxlab train task=cartpole/skrl.ppo seed=null
```

```{note}
Hydra can override typed algorithm fields directly. For example: `algo.agent.learning_rate=5e-4`. Field paths depend on the selected Task; the complete defaults are in `motrix_rl/src/motrix_rl/configs/algo_base/`.
```

### Auto-play and Resume

```bash
# After training finishes successfully, play the best policy of this run
mxlab train task=g1-walk-flat/motrix.fastsac play=true

# Resume from a run directory or a checkpoint
mxlab train task=g1-walk-flat/motrix.fastsac \
  resume=/path/to/run

# Enable rendering to monitor the training process
mxlab train task=cartpole/skrl.ppo render=true
```

Training and playback are separate operations: `play=true` replays the best policy after a successful training run, while `mxlab play` reopens a saved run later. Export a trained policy artifact with:

```bash
mxlab export-onnx run_dir=/path/to/run output=/tmp/policy.onnx
```

### Common Hydra Overrides

| Override             | Description                                                               | Default source        |
| -------------------- | ------------------------------------------------------------------------- | --------------------- |
| `task=...`           | Environment, framework, algorithm, backend delta                          | Required for training      |
| `task.train_backend` | Training backend (`jax` / `torch`)                                        | Selected Task         |
| `sim`                | Simulator for Direct/Manager environments, independent of the training backend | `null` / auto-select  |
| `num_envs`           | Number of parallel training environments                                  | Selected Task         |
| `seed`               | Fixed seed; `null` chooses one at runtime                                 | Selected Task         |
| `resume`             | Run directory or checkpoint to resume from                                | `null`                |
| `play`               | Play the best policy after training                                       | `false`               |
| `render`             | Enable interactive rendering                                              | `false`               |
| `algo.*`             | Provider-owned typed algorithm settings                                   | Algorithm base + Task |
| `algo.asynchronous`  | Select synchronous or asynchronous FastSAC                                | Selected Task         |
| `logging.*`          | Logging backend and interval                                              | Training root + Task  |
| `checkpoint.*`       | Periodic checkpoint policy                                                | Training root + Task  |

## Training Process Monitoring

### TensorBoard Monitoring

TensorBoard logs are written under the run directory and can be viewed per environment:

```bash
tensorboard --logdir runs/cartpole
```

Besides the standard return and loss curves, if an environment exposes per-term rewards via `state.reward_terms`, they are also logged to TensorBoard during training.

## Model Evaluation and Testing

Playback (play) does not require re-specifying the RL method — the correct `rllib / train_backend / algo` is read automatically from the run's `metadata.json`.

```bash
# Auto-discover and play the best policy of the latest run (recommended)
mxlab play env=cartpole

# Specify a checkpoint (must be able to locate metadata.json above it)
mxlab play env=g1-walk-flat \
  policy=/path/to/run/checkpoints/latest.pt

# Specify the number of playback environments
mxlab play env=cartpole num_envs=100
```

```{note}
Without `policy=...`, the system scans all `metadata.json` files under `runs/{env}/`, picks the latest run, and loads the best policy from its `checkpoints/manifest.json`. See [Training Artifacts: the runs Directory and Checkpoint Structure](runs_and_checkpoints.md) for details.
```
