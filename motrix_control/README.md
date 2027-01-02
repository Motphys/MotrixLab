# Motrix Control

Use this optional Torch library to compose a motion planner and a joint trajectory tracker.
A planner implements `motrix_control.planning.MotionPlanner` and can own its own world model.
The library imports no simulator. Install from the workspace with `uv pip install -e ./motrix_control`
in an environment with the desired Torch build.

See the [Panda example](../examples/franka_pick_place/) and [control design](../wiki/design/motion-control.md).
