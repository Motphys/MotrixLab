# Config Overrides and Tuning

`QuadrupedWalkCfg` directly declares complete `actions`, `observations`, `commands`, `events`, `rewards`, and `terminations`.
Robot-specific config functions create a base instance and directly modify its model, name mappings, and actual task differences.
All six built-in presets share the base recipe and directly adjust robot wiring, dimensions, and terrain. Tune the real Manager declarations on a config
instance rather than maintaining a separate recipe or a long-argument assembly factory.

## 1. Define a config

Start from the registered Go2 flat config and edit its actual declarations:

```python
from motrix_env_core import registry
from motrix_env_core.manager.observations import UniformNoiseCfg

cfg = registry.make_env_config("go2-walk-flat")
cfg.actions["joints"].action_scale = 0.25
velocity = cfg.commands["velocity"].velocity
velocity.lower = (-0.5, -0.3, -0.8)
velocity.upper = (1.0, 0.3, 0.8)
velocity.resampling_seconds_range = (5.0, 10.0)
cfg.observations["policy"].terms["gyro"].noise = UniformNoiseCfg(amplitude=0.2)
cfg.observations["policy"].terms["gyro"].scale = 0.25
```

## 2. Control and delay

Actions produce target angles through `q_target = q_key_pose + action_scale * action`. Increasing `action_scale`
amplifies physical response to the same action and inversely reduces numerical action-space bounds. The robot config owns
the default pose and actuator position/effort limits. Verify pose and joint limits before tuning scale with PD response.

`scene.objs.robot.actuators` is the sole delay configuration source. Each actuator group declares control-step lags
with `delay_min_lag` / `delay_max_lag`: both `0` disables delay, both `1` fixes one step, and `(0, 1)` samples 0/1 step per episode.
For example, declare random delay for an imported actuator group before assembling the scene:

```python
from motrix_env_core.config.scene.actuator import RefActuatorCfg

robot.actuators = {
    "walk": RefActuatorCfg(names=actuator_names, delay_min_lag=0, delay_max_lag=1),
}
```

Robot configs directly declare actuator groups. Delay is independent of randomization events and affects actuator targets; observations and action-rate rewards retain raw
policy action history. Keep action scale, order, and delay assumptions consistent with deployment.

## 3. Velocity commands and gait

`cfg.commands["velocity"].velocity` (`VelocityCommandCfg`) configures body-frame `[vx, vy, yaw_rate]` (m/s, m/s, rad/s).
Built-in defaults use `[-1,1]` bounds per axis. `resampling_seconds_range=None` disables in-episode resampling; otherwise each lane samples
a timer in seconds and resamples on the control step when elapsed control time reaches it. Uniform sampling comes first,
optional `hard_cases` replacement next, and standing sampling last.
`hard_case_curriculum` linearly interpolates probabilities between training-iteration points, using control-step counts and
`hard_case_curriculum_steps_per_iteration`, not an implicit runner iteration callback.

With `standing_episode=True`, reset samples standing once; standing episodes retain zero commands across resampling.
Otherwise standing is sampled with every new command. Below `standing_threshold`, hidden phase freezes while published
phase is zero plus diagonal offsets, not permanently all-zero feet.
All six presets use `[-1,1]` bounds, standing probability `0.1`, threshold `0.1`, and `10 s` resampling.
Before widening ranges, check tracking kernels, terrain extent, and whether play/deploy bindings remain inside the training distribution.

`commands["velocity"].gait_frequency` is in Hz; increasing it shortens the cycle. `trot_pairs=((0,3),(1,2))` indexes FL, FR, RL, RR.
`cfg.commands["velocity"].swing_fraction` sets the swing fraction, with stance boundary `1-swing_fraction`.
Optional `gait_schedule_enabled` adjusts frequency and swing fraction with command speed; all six built-in presets disable it.
These parameters change reward references, not direct foot-control trajectories. Check clearance and swing duration together.

## 4. Observation scales and noise

For affected raw signals, standard Manager computes:

$$
x_{obs}=s\,(x_{raw}+u\,amplitude),\qquad u\sim U(-1,1)
$$

Noise is declared directly on each `FuncObservationCfg.noise=UniformNoiseCfg(amplitude=...)`; the formula uses that configured amplitude directly. `noise=None` or group `enable_corruption=False` disables it.
Policy and value sample independently. `term.scale` sets signal scale; three-axis command scales live in
`terms["command"].params["scales"]`. The insertion order of value `terms` determines linear-velocity placement.
Larger scales amplify network inputs and smaller scales attenuate them; neither changes simulation state, commands, or rewards.
Training uses 49-dimensional policy and 52-dimensional value inputs; deployment consumes only the 49-dimensional policy
input and must reproduce its scales and component order. Go1 joint observations, actions, default angles, reset, and rewards
share native FR, FL, RR, RL order; feet/contacts/phases remain FL, FR, RL, RR. Older Go1 checkpoints are incompatible and
require retraining. Go2/ANYmal-C orders are unchanged.

## 5. Reward tuning

`cfg.rewards` is the actual `dict[str, FuncRewardCfg]`. Edit term `weight` / `params` directly, or remove an entry to disable it:

```python
cfg.rewards["tracking_ang_vel"].params["sigma"] = 0.05
cfg.rewards["similar_to_default"].weight = -0.03
```

Actuator-force readings require explicit `ActuatorForceSensorCfg` declarations in `scene.sensors` and matching exact names in reward sensor queries.
Each contribution is `raw * weight * ctrl_dt`, already including dt in `state.reward_terms`. Total reward is not positive-clamped;
changing control period also requires checking control response,
difference terms, and delay duration in seconds.

The following are keys in the corresponding `FuncRewardCfg.params`, not fields on a separate reward config class.

| Term / parameter | Tuning consideration |
| --- | --- |
| `tracking_lin_vel.sigma` / `tracking_ang_vel.sigma` | Exponential-kernel denominators without another square; linear `sigma` controls non-positive vx only, while angular `sigma` controls yaw tracking |
| `tracking_lin_vel.forward_sigma` / `lateral_sigma` | Required denominators for positive vx / all vy respectively; set both explicitly to `sigma` for isotropic tracking, or decrease the relevant denominator for stricter tracking |
| `base_height.target` / `swing_feet_z.base_height_target` | Height above ground in m; couple to standing pose and initial z |
| `swing_feet_z.target_foot_height` | Foot-lift target in m; balance leg length and terrain against dragging or excessive range |
| `swing_feet_z.height_sigma` | Height-kernel scale, squared in computation; smaller narrows tolerance |
| `swing_feet_z.penalty` | `True` (default) selects squared world-z height error with a negative weight; `False` switches to the body-relative exponential kernel: also change `weight` to a positive value and retune its magnitude; `height_sigma` and `base_height_target` then apply |
| `similar_to_default.standing_gain` | Standing posture multiplier; excessive values can hinder recovery |
| `dof_acc.reduction` | `max` constrains the peak; `sum` aggregates all joints |

A declared `feet_spacing` term requires a `default_feet_width` Tensor (front/rear widths, m) in its `params`;
`base_com_position` requires a `default_base_com_forward_offset` Tensor (m). Derive these from the unrandomized nominal
stance, not the first randomized reset. They are neither extra base-config parameters nor `FootState` state.

## 6. Randomization, terrain, and playback

Randomization is declared by `sim_reset` and `interval` events in `cfg.events`; commands, spawn positions, and observation noise are independent.
kp/damping multiply nominal values; base mass is `nominal * scale + offset`; COM receives symmetric per-axis offsets.
Friction replaces only ground sliding friction, retaining torsional/rolling components.
Friction-event `params["high_traction_sampling"]=True` uses `sqrt(U)` to favor higher friction. Widen ranges gradually and verify
physical validity and policy robustness separately; successful config construction is not training evidence.

`events["push"].interval_range_s` declares the standard pre-physics interval in seconds. Push overwrites world XY velocity and sets z to zero.
To disable push, remove the event:

```python
del cfg.events["push"]
```

With `spawn_xy_range>0`, spawn z is raised by the highest of nine nearby terrain samples;
zero uses the configured position without extra terrain raising.
The built-in height field uses seed `0`, a `64 m × 64 m` area, `320 × 320` grid, and `0.1 m` height scale.
`max_episode_seconds` defaults to `20 s` and only causes truncation; collision/tip-over rules are selected independently per preset.
Configure the training threshold directly in `terminations["fallen"].params["minimum"]`.
Go2 deployment exports that same threshold (default `0.5`). Export requires the standard `fallen` function with the `upvector` sensor and `minimum` parameter; missing or unsupported declarations are rejected.

`cfg.for_play()` replaces real declarations: it disables command resampling and hard cases, initial-state/physical randomization,
and push, and sets actuator delays to zero. Spawn-position sampling remains.
`cfg.for_play()` removes observation noise from all groups without modifying the original training configuration.
Playback removes the task-owned events `"randomize_kp"`, `"randomize_damping"`, `"randomize_mass"`, and `"push"` by exact name; events already removed are allowed.
It updates the `sim_reset` event named `"reset_state"` and the `"velocity"` command. Other custom events remain unchanged, regardless of their name prefix; define any custom playback behavior explicitly.
This does not alter observation/action encoding contracts in deployment artifacts.
