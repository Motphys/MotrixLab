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

`cartpole-depth` requires the `motrixsim` backend and reuses the same cart, rail and motor with a raycast depth camera configured in `CartPoleDepthCfg.scene.sensors` (0.1–20 m range, mounted on `depth_mount` in `cartpole_depth.xml`, which isolates the cart and pole in collision group 1). The SKRL Torch PPO recipe selects the horizontal-flip odd-action visual model factory (`algo.models.factory._target_: motrix_rl_skrl.torch.models.make_horizontal_flip_odd_action_image_models`), which reuses the shared CNN + `SpatialSoftmax` encoder with independent policy and value MLP heads and enforces horizontal reflection symmetry (odd policy, even value); the recipe also disables pixel-wise preprocessors (`algo.agent.observation_preprocessor: null`, `algo.agent.state_preprocessor: null`). Both actor and critic receive a `(2, 96, 96)` observation containing two metric depth frames spaced 20 ms apart at 100 Hz (`[d_{k-2}, d_k]` from the backend's raycast camera sensor cache), with background and missed rays set to zero. At reset the task samples initial states only (no physical domain randomization): cart position within ±0.3 m, pole angle within ±0.1 rad, cart velocity within ±0.2 m/s and pole angular velocity within ±0.25 rad/s, filling both frame channels with the initial depth frame.

The per-step reward is `(1.0 - 10.0 * terminated - 2.5 * angle^2 - 0.04 * |angular_speed| - 0.7 * min(|x| / 0.8, 1.0)) * ctrl_dt` (`ctrl_dt = 0.01 s`). An episode terminates if the cart moves beyond ±0.8 m, the pole angle exceeds ±0.2 rad, or the calculated reward is nonfinite. In the nonfinite case, the step falls back to `(1.0 - 10.0) * ctrl_dt`. The 20-second limit truncates the episode and bootstraps from the pre-reset `final_obs`.

```bash
mxlab train task=cartpole-depth/skrl.ppo.torch
mxlab play env=cartpole-depth
```
