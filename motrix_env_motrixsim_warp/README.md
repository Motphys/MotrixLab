# MotrixSim Warp Backend

`motrix-env-motrixsim-warp` is the optional NVIDIA CUDA physics backend for MotrixLab.
It registers `motrixsim-warp` through the `motrix_env.sim_backends` entry point.
The plugin compiles scenes and model metadata directly through the MotrixSim SDK.

From the workspace, install it with `sh install.sh --gpu cuda --sim-gpu`.
Select Warp with `sim=motrixsim-warp`. Use `sim_device=cuda:1` to target a specific visible GPU.
The SDK wheels support Linux x86-64 and AArch64 and Windows x86-64.

The backend serves device-resident state and native sensor channels. It supports
position actuator gains on joints and floating bases, joint parameter overrides,
and per-world size overrides for spheres, capsules, cylinders and boxes.
Each world can also override gravity, three-component friction, contact response
and impedance, and apply persistent forces and torques to dynamic links.

Use the CPU backend for contact, touch and actuator force sensors, current-pose
collision queries, link contact forces, raycast camera images, or runtime
overrides of mass and center of mass.

See the [GPU backend design notes](../wiki/design/motrixsim-gpu.md) for capability limits.
