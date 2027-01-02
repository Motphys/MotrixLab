# Task Environment Design

`QuadrupedWalkCfg` assembles body-frame planar velocity $v_x$, $v_y$, and yaw rate $\omega_z$ tracking
as a robot-independent task run by standard `ManagerBasedRLEnv`. The shared task owns actor and critic observations, joint-position residual control,
four-foot contacts and diagonal-trot phase, rewards, reset, and termination. A concrete robot supplies its model, default
pose, base link, and four foot-contact geoms through the `QuadrupedRobotCfg` in `QuadrupedWalkCfg.scene`; the task
config supplies exact sensor queries and numerical parameters.

## Action space

Let $A$ be the actuator count. The action space is an $A$-dimensional continuous `Box`, with one dimension per
joint-targeting actuator. The policy output is a joint-position residual around the pose selected by `actions["joints"].key_pose`:

$$
q_{target}=q_{key\_pose}+action\_scale\cdot a
$$

The lower and upper bounds of each action dimension are computed separately from the actuator control range:

$$
a_{min,i}=\frac{q_{min,i}-q_{key\_pose,i}}{action\_scale},\qquad
a_{max,i}=\frac{q_{max,i}-q_{key\_pose,i}}{action\_scale}
$$

Action bounds are therefore usually asymmetric and can differ between joints. Only the actuator groups in
`scene.objs.robot.actuators` declare target delay, using `delay_min_lag` / `delay_max_lag`, both defaulting to `0`.
Delay affects physical targets, not the raw policy action history used by observations and action-rate rewards.

## Observations

The environment uses asymmetric actor-critic observations. Let $F$ be the foot count; a quadruped config supplies four
feet in front-left, front-right, rear-left, and rear-right order, so $F=4$.

| Observation                               | Actor | Critic | Notes                                                        |
| ----------------------------------------- | ----: | -----: | ------------------------------------------------------------ |
| Body-frame angular velocity               |     3 |      3 | Read from the gyro query; optional uniform noise              |
| Negative up-vector                        |     3 |      3 | Negated value from the up-vector query; optional uniform noise |
| Joint-position residual from the key pose |   $A$ |    $A$ | Optional uniform noise                                       |
| Joint velocity                            |   $A$ |    $A$ | Optional uniform noise                                       |
| Current action                            |   $A$ |    $A$ | Current policy output                                        |
| Velocity command                          |     3 |      3 | $v_x$, $v_y$, and $\omega_z$                                 |
| Four-foot gait phase                      |   $F$ |    $F$ | One phase value in $[0,1)$ per foot                          |
| Body-frame linear velocity                |     — |      3 | Privileged critic input; optional uniform noise              |

The actor dimension is $9+3A+F$, and the critic adds 3 dimensions. For $A=12$ and $F=4$, these are 49 and 52 dimensions.
Joint observations, actions, default poses, reset bindings, and actuator-force readings must use consistent joint order.
Foot positions, contacts, and phases independently use FL, FR, RL, RR order; do not infer one ordering from the other.
A checkpoint is only compatible when the actual observation/action encoding agrees, not merely its dimensions.

`policy` and `value` are independent observation groups. The shared defaults disable value noise; policy uses symmetric
uniform noise before scaling. Policy noise amplitudes for gyro, joint position, joint velocity, and up-vector are
`0.2`, `0.01`, `1.5`, and `0.05`. Scales for gyro, joint velocity, command, and value linear velocity are
`0.25`, `0.05`, `(2,2,0.25)`, and `2`; value linear velocity comes first. The shared defaults do not stack history.
The table above follows policy order.

## Diagonal-trot reference

The sole `commands["velocity"]` term is a `QuadrupedWalkCommand`, owning velocity, phase, and nested
`feet: FootState` snapshots and history; there is no separate `feet` command. The environment advances a normalized cycle at `gait_frequency`. At the default `2 Hz`, the phase increases by
`ctrl_dt * gait_frequency` each control step. `trot_pairs=((0, 3), (1, 2))` groups the front-left with the rear-right
foot and the front-right with the rear-left foot. Feet in one pair are synchronized, and the two pairs are half a cycle
apart. With default `swing_fraction=0.4`, phase below `1-swing_fraction=0.6` requests stance; the remainder requests swing.

When the command norm is below `commands["velocity"].velocity.standing_threshold`, the hidden shared phase freezes rather than
resetting to zero. Published observation/reward phases use zero plus the diagonal offsets, normally `[0,0.5,0.5,0]`.
All four feet request stance at the default swing fraction. Immediately after reset all four published phases are zero;
offsets appear after the next real control step. Motion resumes from the frozen phase.
Rewards use the command and phase from the observation that selected the action; after reward evaluation,
`advance()` commits history and prepares the next command and phase. Initialization and observation publication do not advance clocks.

Four contact sensors determine whether the feet touch the ground, and four foot-position sensors report foot positions in
a body reference frame. Contact matching, swing clearance, and early swing-contact rewards all consume these states.

## Reward design

The shared configuration declares these 13 terms:

| Reward term | Computation | Design purpose |
| --- | --- | --- |
| `tracking_lin_vel` | Exponential kernel of body XY velocity error | Track translation |
| `tracking_ang_vel` | Exponential kernel of yaw-rate error | Track turning |
| `lin_vel_z` | Squared body z velocity | Suppress vertical motion |
| `ang_vel_xy` | Squared roll/pitch rates | Suppress oscillation |
| `action_rate` | Squared consecutive raw-action differences | Smooth actions |
| `similar_to_default` | Absolute joint-pose offsets; multiply by 11 when standing | Constrain posture |
| `contact` | Fraction matching phase contact reference | Contact timing |
| `swing_feet_z` | Squared world-z target error over swing feet; moving only, without a non-contact requirement | Swing clearance |
| `dof_acc` | Sum `((joint_velocity - previous_joint_velocity) / ctrl_dt)^2` | Limit acceleration |
| `hip_pos` | Squared hip offsets times 0.8-abs(vy_command) | Lateral-command posture constraint |
| `torques` | Squared native actuator-force readings | Limit actuator load |
| `dof_vel` | Squared joint velocities | Limit joint speed |
| `feet_slip` | Squared world XYZ difference velocities of contacting feet | Limit contact-foot motion |

Each term contributes `raw * weight * ctrl_dt`; `state.reward_terms` includes dt and sums to step reward. There is no positive
clamp or clipping of negative total reward. In table order, weights are `1`, `0.5`, `-2`, `-0.05`, `-0.01`, `-0.1`, `0.96`,
`-50`, `-2.5e-7`, `-1`, `-1e-5`, `-1e-3`, and `-0.1`. Tracking sigmas are `0.25`.
Foot-height targets are configured in reward parameters to match the model and terrain.
`base_height`, `swing_contact`, and other optional terms are absent from the default mapping. There is no reward-weight curriculum.
Optional stance-width and COM references belong directly in the corresponding term's `default_feet_width` /
`default_base_com_forward_offset` Tensor parameters.

## Termination conditions

| Type                  | Status       | Condition                                          | Meaning                                                |
| --------------------- | ------------ | -------------------------------------------------- | ------------------------------------------------------ |
| Tip-over termination  | `terminated` | The up-vector z component is no greater than `terminations["fallen"].params["minimum"]` (default `0.5`) | The robot has tipped substantially or inverted         |
| Time-limit truncation | `truncated`  | Episode time reaches `max_episode_seconds`         | Normal completion at the time limit rather than a fall |

Tip-over and selected-geom ground collisions are failure terminations; each preset declares which body geoms
must not contact the ground. Collision selection must distinguish permitted foot contact from unwanted body or leg contact.
The shared tip-over threshold is `0.5` and the episode time limit is `20 s`; both are configurable.
Task termination declarations do not by themselves establish deployment safety guarantees.

## Reset logic

Reset restores the configured base position, orientation, and key joint pose, with zero velocity by default.
Manager clears action history and resets commands and phase. Enabled initial-state randomization then changes pose or velocity.
Refreshed foot state seeds difference history before the first physics step, preventing cross-episode differences.

| Randomized quantity | Sampling | Timing | Purpose |
| --- | --- | --- | --- |
| Velocity command | Uniform per-axis `lower`/`upper`; optional hard-case replacement, then standing sampling | Reset; optional timed `resampling_seconds_range` | Translation, turning, and standing targets |
| Initial x/y | `[-spawn_xy_range, spawn_xy_range)`; add highest of nine nearby terrain samples to z | Reset, only if `spawn_xy_range>0` | Terrain coverage without ground penetration |
| Initial pose/velocity | Optional random joint-pose multiplier and symmetric noise; symmetric joint/base velocity noise | When enabled `sim_reset` events run | Initial-state diversity |
| Observation noise | `U(-1,1) * amplitude`, then observation scaling | Each publication, independently per policy/value group | Sensor-error robustness |
| Physical parameters | Optional kp, damping, ground sliding friction, base mass, and COM | Reset, only explicitly enabled terms | Dynamics diversity |
| Actuator-target delay | Zero by default; custom groups may declare integer lag ranges | Reset, as declared by robot actuator groups, independent of `sim_reset` events | Control latency |
| Horizontal push | Overwrite world XY velocity with symmetric uniform samples and set z velocity to zero; not an additive impulse | Standard Manager pre-physics interval event | Disturbance recovery |

Reset perturbation ranges belong to the `sim_reset` event parameters. Choose joint-angle multipliers and velocity amplitudes
that provide initial-state diversity without routinely creating penetrations or unrecoverable poses for the selected model.
Physical randomization uses explicitly enabled events; a listed capability does not imply it is enabled.
With nonzero spawn range, terrain-aware placement adds the highest sampled footprint height to the configured initial z.
The initial pose, spawn range, and actuator settings are supplied by the concrete preset.
