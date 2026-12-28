# motrix_rl_appo

Torch asynchronous PPO implementation for MotrixLab, using V-trace value
correction, an IMPACT-style clipped importance-weighted policy objective, and a
target actor. The collector and learner run in separate processes with a bounded
shared-memory rollout queue. This package is an implementation dependency, not a
public framework provider or entry-point package; the public provider name and
configuration registration are owned by `motrix_rl_builtin` as `motrix.appo`.
It does not depend on Ray or RSL-RL.

Install from the workspace with `sh install.sh` (add `--rslrl` for the comparison
baseline). The default builtin dependency set includes APPO; no separate extra is
needed. Use the public algorithm name through the unified CLI:

```sh
mxlab train task=cartpole/motrix.appo
mxlab train task=go2-walk-flat/motrix.appo
```

By default the actor learns one log standard deviation per action. Set
`algo.actor.std_type=scalar` to learn standard deviations directly and
`algo.actor.state_dependent_std=true` to predict them from observations.
`algo.actor.init_noise_std` and optional `algo.actor.std_range=[0.2,50.0]`
use standard deviation units for both parameterizations. The initial value must
lie within the configured bounds. Restore checkpoints with their original actor
configuration; playback and ONNX export still return only the mean.

Set `algo.actor.gru_hidden_dim=256` for a recurrent actor (default `0` keeps the
feed-forward actor and its checkpoint layout). `build_actor` is the only place
that maps this field to a class: `Actor` is the feed-forward policy and
`RecurrentActor` subclasses it with the GRU in front of the shared head. The
training path asks the actor through `is_recurrent` and `memory_size` instead of
reading the configuration, so another network shape is a new `Actor` subclass plus
one branch in `build_actor`. A GRU consumes the configured policy
input, so select single-frame observations in the environment when history stacking
is not wanted. The critic stays feed-forward. Each minibatch holds complete rollout
sequences, so `algo.algorithm.num_mini_batches` must not exceed `num_envs`. Memory
persists across chunks and resets on episode boundaries; playback maintains it.
For GRU actors, `compile` compiles the critic and loss together while the actor,
sequence packing and collector sampling stay eager. `cuda_graph` captures the learner
minibatch update instead and requires `fused_optimizer=true` and `num_envs` divisible
by `num_mini_batches`. A minibatch with more internal episode boundaries than lanes
uses the variable-length eager update. Collector sampling stays eager in both modes.

`algo.algorithm.separate_grad_clip=true` clips actor and critic gradients to
`max_grad_norm` independently instead of under one shared cap.

Set `algo.log_mean_action_metrics=true` to log `env/episode/mean_action_delta_rms`
and `env/episode/mean_action_jerk_rms` from the same forward pass used for
sampling. These measure first and second differences of the policy mean, not
sampled actions or physical joint jerk. Both start with zero history per episode;
RMS is taken across actions before averaging over steps and completed episodes.

Transition transport defaults to `algo.transition_transport=auto`: collector inference and
learner on the same CUDA device use a CUDA-IPC ring; other combinations use host
shared memory. Set `algo.transition_transport=host` or `cuda_ipc` for explicit comparisons.
The chunk storage follows the transition path: IPC keeps the rollout on the
inference GPU and publishes it by D2D copies; host transport uses CPU chunks.
For Warp-compatible tasks, use `sim=motrixsim-warp sim_device=cuda:0` in train or play. The learner
defaults to the CUDA simulation device, and collector inference defaults to the
learner device. Set `algo.device` and `algo.collector_device` to override them.
With CPU simulation and CUDA inference, observations and actions cross the host
boundary each step.

`algo.weight_transport=auto` independently selects CUDA-IPC parameter slots for
same-GPU learner/collector inference, otherwise host slots. Force `host` or
`cuda_ipc` for comparisons; unavailable explicit IPC raises an error. Actor and
critic parameters use the selected transport; normalizer statistics remain in
host shared memory, with int64 counts and the same bundle version checks.

The collector uses the framework's configured CPU scheduling policy, applying
startup placement before runtime imports and activating sampling affinity after
the first successful rollout. The learner retains its own process defaults.

The collector approximates timeout bootstraps with the pre-action critic value
only for truncations without termination. The learner stops traces at either
boundary and uses explicit chunk endpoints. Checkpoints support warm resume,
not exact restoration of the collector's environment trajectory.
Playback and ONNX export use the policy mean. Multi-collector training
is not provided; asynchronous training rendering is explicitly unsupported.

Export a trained run through the unified command; the default `sh install.sh`
installation includes the ONNX dependencies:

```sh
mxlab export-onnx run_dir=<run-dir> output=/tmp/policy.onnx
```

The exporter restores the actor from the saved task configuration and selected
APPO checkpoint, including trained observation normalization (or identity when
disabled). Load only trusted checkpoints: training artifacts include pickled RNG
state. Export runs on CPU without the training device; missing actor/normalizer
state or incompatible architecture settings produce errors. The actor declares
its step contract and the shared pipeline in `motrix_rl.deploy.torch_onnx` exports
it; the exporter only restores the actor from the checkpoint. The float32 policy
accepts dynamic batches in the declared observation/history order and returns raw
deterministic actor means without task-specific action transforms.

A feed-forward actor is `obs -> actions`. A GRU actor is one recurrent step with
two inputs, `obs` and `hidden`, and two outputs, `actions` and `next_hidden`; the
caller feeds the returned memory into the next step and zeroes it at episode
boundaries. Its report lists `hidden`/`next_hidden` under `extra_inputs` and
`extra_outputs` with one parity entry each, the export summary reports them, and
the model metadata carries `hidden_dim`. The ONNX Runtime validator checks every
output. Full deployment artifact/task integration is separate from policy ONNX
export, and the stateless `onnx/v1` deployment policy component does not wrap
policies with further step inputs.

The Go2 flat/rough and ANYmal-C flat task recipes default to CUDA Graph with
fused Adam, matching their validated training configuration:

```sh
mxlab train task=go2-walk-flat/motrix.appo
# Override for CPU execution or an eager comparison:
mxlab train task=go2-walk-flat/motrix.appo algo.device=cpu algo.collector_device=cpu algo.algorithm.execution=eager algo.algorithm.fused_optimizer=false
# Alternative compiled loss:
mxlab train task=go2-walk-flat/motrix.appo algo.algorithm.execution=compile
```

Training keeps supported execution requests unchanged. A `cuda_graph` request on a CPU or MPS learner automatically
falls back to `compile`, logging the requested mode, resolved mode and device before starting either worker. This
is a device preference, not per-run autotuning; compilation errors still propagate rather than silently falling back.
The saved task recipe retains the requested mode, while startup logs record the resolved mode.

For feed-forward actors, `execution=compile` compiles both the learner loss and collector sampling on CPU, CUDA and MPS.
`cuda_graph` captures learner minibatch updates and uses compiled collector sampling; it does not capture the
collector or environment step. `eager` retains eager execution on both sides.
MPS supports the compiled path with native fused Adam. Tensor sampling preserves the Gaussian policy but may
consume a different random sequence than distribution-based sampling. Host rollout storage reuses CPU observations,
actions and rewards to avoid redundant device round trips; inference and timeout bootstrap still use the collector
device. MPS training quality and throughput require task-specific validation; these settings do not establish full
ARM transport support.

## Collector benchmark

```sh
mxlab bench appo.collector.step --env cartpole --num-envs 2048 --device cpu --steps 100 --warmup 10 --json
```

Each timed call collects a complete rollout chunk (40 environment steps by default)
through the production `ChunkCollector`, including stochastic policy inference,
observation/action transfers, rollout storage, timeout bootstrapping and metrics.
Throughput counts `num_envs * rollout_steps` transitions per call; `--steps` and
`--warmup` count chunks, not individual environment steps. `--device cuda:0` runs
inference on CUDA; storage defaults to the inference device and can be selected
with `--storage-device`. CUDA work is synchronized at each chunk boundary.
When topology placement is enabled, one additional untimed setup chunk initializes
lazy environment kernels before narrowing caller affinity; it advances the environment
and RNG before the requested warmup. The policy is untrained and uses the generic APPO network defaults, not a task
recipe or checkpoint. No learner, weight refresh, IPC publication or queue
backpressure is included, so this measures standalone collection rather than
end-to-end training throughput.

The generic provider and CartPole defaults remain `eager` for CPU support.
CUDA Graph requires a CUDA learner, fused Adam, and
fixed, equally sized minibatches. Compile/capture startup cost is separate from
steady-state performance. Floating-point fusion can change adaptive KL decisions
near a threshold; accelerated runs are not promised to be bitwise identical.

Training runs a live console in the parent process: overview/timing/system
views switch with 1/2/3 in a TTY, plain text is throttled when stdout is not a
TTY, and startup stages plus the last saved checkpoint are shown. FPS counts
learner-consumed transitions; episode return/length use raw completed episodes
from consumed chunks; queue depth is the rollout queue in chunks; stage
timings are host wall times of concurrent collector and learner processes and
are never summed into a serial total. Collector stdout/stderr/warnings are
redirected to `run_dir/logs/collector.log`; collector failures still travel
the error channel with the log path reported. Console and persisted metrics
share canonical learner/environment/diagnostic values and recent-100 completed
episode means. Timing values use the same measured boundaries and mean reduction,
with independent console and logging windows; see the
[training console contract](../wiki/design/training-console.md).

Algorithm and data ownership details: [APPO design](../wiki/design/appo.md).
