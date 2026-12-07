# CartPole

CartPole is a classic control task in reinforcement learning. The goal is to keep the pole balanced by controlling the cart's left-right movement.
![cartpole](/_static/images/poster/cartpole.jpg)

## Task Description

-   **State Space**: Cart position, cart velocity, pole angle, pole angular velocity
-   **Action Space**: Apply force left or right
-   **Reward Function**: +1 reward for each step the pole stays upright
-   **Termination Conditions**: Pole angle exceeds ±15 degrees or episode length exceeds 10 seconds

## Quick Start

### 1. Environment Preview

```bash
mxlab view env=cartpole
```

### 2. Start Training

```bash
mxlab train task=cartpole/skrl.ppo
```

### 3. View Training Progress

```bash
tensorboard --logdir runs/cartpole
```

### 4. Test Training Results

```bash
mxlab play env=cartpole
```

> **Tip**: The system finds the latest metadata-backed run under `runs/cartpole/` and loads its `best_policy` artifact. Use `policy=...` to select another checkpoint from a metadata-backed run.

## Expected Results

-   Pole angle stays within ±5 degrees most of the time
-   Cart displacement range is reasonable

## Performance

![Episode return](/_static/images/performance/cartpole.svg)

The current curve uses the single random seed `42`; no confidence interval is shown. The bottom axis reports total environment steps. The top axis reports elapsed wall time.

| Training Task       | TensorBoard metric             | Seeds |
| ------------------- | ------------------------------ | ----- |
| `cartpole/skrl.ppo` | `Reward / Total reward (mean)` | `42`  |

## Troubleshooting

If training performance is poor, you can try:

1. Adjust learning rate (try 1e-4 to 1e-3)
2. Increase number of environments (more parallel training)
3. Adjust reward function weights
4. Check if physical parameters are reasonable

## Depth-based CartPole

`cartpole-depth` uses the same cart, rail and motor with a raycast depth camera configured on the simulation scene (`cartpole_depth.xml`, isolating the cart and pole in collision group 1). The SKRL Torch PPO recipe on MotrixSim trains the actor and critic with a shared CNN + `SpatialSoftmax` encoder, separate policy and value MLP heads, disabled pixel-wise preprocessors (`observation_preprocessor: null`, `state_preprocessor: null`), and horizontal mirror symmetry (`image_mirror_symmetry: true`, yielding an odd policy and an even value function). Both receive a `(2, 96, 96)` observation containing two metric depth frames spaced 20 ms apart at 100 Hz (`[d_{k-2}, d_k]` from the backend's raycast camera sensor cache). Background and missed rays are zero. At reset the task samples cart position within ±0.3 m, pole angle within ±0.1 rad, cart velocity within ±0.2 m/s and pole angular velocity within ±0.25 rad/s, filling both frame channels with the initial depth frame.

The per-step reward starts at 1, subtracts squared pole angle, absolute pole angular speed, normalized cart center distance (`min(|x| / 0.8, 1.0)`), and failure costs, then multiplies by the control step duration. An episode terminates if the cart moves beyond ±0.8 m, the pole angle exceeds ±0.2 rad, or the calculated reward is nonfinite. In the last case, the step uses only the base reward and failure penalty. The 20-second limit truncates the episode and bootstraps from the pre-reset `final_obs`.

```bash
mxlab train task=cartpole-depth/skrl.ppo.torch
mxlab play env=cartpole-depth
```
