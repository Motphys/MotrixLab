# Quadruped Navigation

## Overview

The generic quadruped navigation task drives a quadruped robot toward a randomly sampled target
position and heading on flat ground. It is implemented once as a Manager-API task family
(`QuadrupedNavigationEnvCfg`) and registered per robot; the environment implementation is the shared
`ManagerBasedRLEnv`, and each preset only supplies the robot model and its action scale.

| Env ID | Robot | Action scale | Episode limit |
| ------ | ----- | ------------ | ------------- |
| `anymalc-navigation-flat` | ANYmal-C (12 joints) | 0.06 rad per unit action | 7 s |
| `go2-navigation-flat` | Unitree Go2 (12 joints) | 0.06 rad per unit action | 7 s |

```{note}
Demonstration media for this task family has not been regenerated after the Manager-API migration;
the legacy ANYmal-C video embedded on this page previously showed the retired marker-based scene.
```

Train with the built-in APPO recipes:

```bash
mxlab train task=anymalc-navigation-flat/motrix.appo
mxlab train task=go2-navigation-flat/motrix.appo
```

Visualize without training:

```bash
mxlab view env=anymalc-navigation-flat
```

---

## Task description

At every episode reset the task samples, per environment:

- a **spawn position** on the ground plane, uniformly in `[-10 m, 10 m] × [-10 m, 10 m]`;
- a **target position** offset relative to the spawn, uniformly in `[-5 m, 5 m] × [-5 m, 5 m]`;
- a **target heading**, an absolute yaw uniformly in `[-π, π]`.

The command term derives a desired planar velocity from the current base pose: the world-frame
direction toward the target is clamped to ±1 m per axis and rotated into the base frame, and the
wrapped heading error drives a desired yaw rate with an 8° deadband. These three values
(`[vx, vy, wz]` in the base frame) form the published command consumed by observations and the
velocity-tracking rewards. The target is **reached** when the distance is below 0.3 m and the
heading error is below 15°.

No physical parameters (mass, friction, actuator gains) are randomized; the randomization above is
task and initial-state randomization only.

The scene carries three visualization-only mocap markers (no collision, no physics): a green arrow
placed on the sampled target pose at reset, and two heading arrows that follow the robot every
control step — green for the actual base-velocity direction, blue for the desired navigation
direction. Below 0.05 m/s or once the target is reached, the affected arrow rests on the base
heading, so the two align exactly when the lane is stationary or done. A `mode="step"` event
term writes the heading arrows through the same pre-physics write program as the action ctrl
writes, and is injected only for play/view through `for_play()` — the training configuration
omits the `events["heading_arrows"]` key while retaining the `sim_reset` event, avoiding per-step heading-arrow writes.

## Action space

Position control over all 12 joints. The per-actuator action bound is symmetric:

$$
a_{\max} = \frac{\max(|q_{\text{lo}} - q_0|,\ |q_{\text{hi}} - q_0|)}{s}
$$

where `q_lo/q_hi` are the actuator control limits, `q_0` the default pose, and `s` the preset action
scale. The applied target is `q = q_0 + a · s`. The action space is therefore `Box` of shape
`(12,)` with per-actuator bounds, not a uniform `[-1, 1]`.

## Observation space

One `policy` observation group; for a 12-joint robot the total width is 53 (= 17 + 3 × A).

| Observation | Dims | Frame | Scale / noise | Meaning |
| ----------- | ---- | ----- | ------------- | ------- |
| Base linear velocity | 3 | base | × 2.0 | Linear velocity of the base |
| Base angular velocity | 3 | base | × 0.25 | Gyro-style angular velocity |
| Projected gravity | 3 | base | — | Gravity unit vector in the base frame |
| Command | 3 | base | — | Desired `[vx, vy, wz]` from the navigation state |
| Navigation state | 5 | mixed | ÷ 5, ÷ π | Position error (2), wrapped heading error, clipped distance, reached flag |
| Joint positions | 12 | joint | × 1.0, noise `[0, 0.01)` | Deviation from the default pose |
| Joint velocities | 12 | joint | × 0.05, noise `[0, 0.1)` | Joint angular velocities |
| Last action | 12 | — | — | Raw policy actions of the current step |

Noise terms are uniform on `[0, amplitude)` applied after scaling and exist only in the policy
observations; there is no separate critic group.

## Reward design

Each term returns a per-environment scalar; the step reward is
`Σ weight × term × ctrl_dt` with `ctrl_dt = 0.02 s`.

| Reward term | Computation | Design purpose |
| ----------- | ----------- | -------------- |
| `tracking_lin_vel` | `exp(-‖v_cmd_xy − v_base_xy‖² / 0.25)` × 1.5 | Track the desired approach direction |
| `tracking_ang_vel` | `exp(-(ω_cmd − ω_z)² / 0.25)` × 0.3 | Track the desired yaw rate |
| `approach` | `clip(min_distance − distance, ±1)` × 4.0 | Reward progress toward the target |
| `arrival` | `10.0` on the first frame the target is reached | One-time arrival signal |
| `stop` | `2·(0.8·exp(-(v_xy/0.2)²) + 1.2·exp(-(\|ω_z\|/0.1)⁴))` × 2.5 while reached | Reward standing still at the target |
| `penalty_lin_vel_z` | `-2.0 × v_z²` | Suppress vertical bouncing |
| `penalty_ang_vel_xy` | `-0.05 × (ω_x² + ω_y²)` | Suppress roll/pitch wobble |
| `penalty_orientation` | `-0.2 × (g_x² + g_y² + (g_z + 1)²)` | Keep the base upright |
| `penalty_ctrl` | `-1e-5 × Σ ctrl²` | Prefer small position targets |
| `penalty_action_rate` | `-0.001 × Σ Δa²` | Prefer smooth actions |
| `distance` | `-1`-weighted current target distance (configured `-0.2`) | Continuous hover gradient near the target |
| `termination` | `-20` on failure-terminated frames | Discourage falling early to escape negative terms |

The desired velocity is zeroed once the target is reached, so the tracking terms keep rewarding a
stable stance instead of overshooting.

## Termination and truncation

| Type | Status | Condition | Meaning |
| ---- | ------ | --------- | ------- |
| Base contact | `terminated` | A geom selected by the robot preset touches a floor geom | Fall or collapsed posture |
| Tilt | `terminated` | Tilt from upright `atan2(‖g_xy‖, -g_z) > 75°` (180° when inverted) | Rollover |
| Time limit | `truncated` | Episode reaches the 7 s limit | Not a failure |

## Reset logic

At episode reset the command reset hook first samples the lane's spawn position and a fresh target relative
to that spawn. The `sim_reset` event then places the base at the sampled spawn with the default orientation
and height, zeros all joint velocities, and restores the default joint pose. Each lane's target
offset is defined in its own spawn frame. There is no dynamics randomization at reset.

## Configuration

The shared `QuadrupedNavigationEnvCfg` owns all task semantics; a new robot preset only needs a
`QuadrupedRobotCfg` scene entry and an `registry.envcfg` factory. The main knobs:

- `commands["navigation"]`: `spawn_xy_range` (default 10.0), `command_range` (target offset and yaw
  bounds), `position_threshold` (0.3 m), `heading_threshold_deg` (15°), `yaw_deadband_deg` (8°);
- `commands["navigation"]` also owns an optional offset-range curriculum (`offset_curriculum_start`,
  `offset_curriculum_seconds`, with the scale published as the `offset_range_scale` metric).
  It is disabled by default: full-range sampling from the start matched the Direct baseline
  better at equal sample budget;
- `rewards`: per-term weights as listed above;
- `max_episode_seconds`, `ctrl_dt`, `sim.dt` per preset;
- `terminations["colliding"].params["colliding"]` declares contacts through `GeomPairCollidingQuery`:
  `first` selects the robot preset's geoms, while `second` defaults to `GeomSelector(entity="floor")`;
  a new robot preset must explicitly select failure-contact geoms rather than treating its root link name as a geom name;
- `terminations["tilted"].params["tilt_limit_rad"]` sets the tilt termination threshold (the radian value of 75° by default).
