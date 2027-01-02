# Motrix Control for MotrixSim

Build `MotrixSimMotionPlanner` from the CPU backend of a single live environment.
Planning uses the full simulation state, including object poses outside the control observations.
The caller owns the environment and must serialize planning with simulation steps.

Install the development workspace with `sh install.sh --all` and run the
[Panda example](../examples/franka_pick_place/). See the [control design](../wiki/design/motion-control.md).
