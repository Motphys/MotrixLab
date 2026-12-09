# MotrixSim Warp Backend

`motrix-env-motrixsim-warp` is the optional NVIDIA CUDA physics backend for MotrixLab.
It registers `motrixsim-warp` through the `motrix_env.sim_backends` entry point.
The plugin compiles scenes and model metadata directly through the MotrixSim SDK.

From the workspace, install it with `sh install.sh --gpu cuda --sim-gpu`.
Select Warp with `sim=motrixsim-warp`. Use `sim_device=cuda:1` to target a specific visible GPU.
The SDK wheels support Linux x86-64 and AArch64 and Windows x86-64.

The backend serves device-resident state, effective actuator and joint overrides,
and per-world size overrides for spheres, capsules, cylinders and boxes.
Tasks requiring contact sensor values, current-pose collision queries, link
contact forces or raycast camera images must use the CPU backend.

See the [GPU backend design notes](../wiki/design/motrixsim-gpu.md) for capability limits.
