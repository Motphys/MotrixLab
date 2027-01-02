# AgileX Piper pick and place

Run a single CPU simulation from the repository root. With the full development workspace installed
(`sh install.sh --all --python 3.10`), activate the environment and select one of the following commands.

```bash
source .venv/bin/activate
python -m examples.piper_pick_place.main
python -m examples.piper_pick_place.main --planner motrixsim
```

Append `--view` to watch the six-axis arm in the interactive viewer. Piper picks up the orange ball
at the blue marker, clears the striped divider, and releases the ball at the green marker.
The two finger slides use opposite signed position targets for the same opening.
No training or policy file is needed.

The scene reuses the repository's [wood textures](../../motrix_envs/src/motrix_envs/manipulation/franka_open_cabinet/xmls/assets/)
from Git LFS. The mounting plate and divider provide the static contact surfaces.
The cables, control box and red push button are visual details only. The button has no control function.

The default route uses fixed joint keyframes. The second command uses MotrixSim 1.1.1 to plan
the transfer between two low poses. The controller measures the ball pose relative to the hand
after lift. The adapter attaches the ball only for the duration of the planning query.
Physical contact with the fingers carries the ball throughout the simulation.

The example uses a fixed scene, search seed and approximate gravity compensation for Piper.
The seed was selected for clearance in this scene. Changing the geometry, start state or seed can produce
a path that the SDK accepts but the arm cannot execute without contact.
At each control step the example checks the ball clearance against the axis-aligned divider
and checks contacts between the divider and the ball, fingers, gripper base or wrist.
It stops on a clearance below 5 mm, contact, loss of grasp, tracking failure or timeout.
After retreat the ball must remain within 2 cm of the target at less than 1 cm/s for half a second.

To try another planner, pass an implementation of
[MotionPlanner](../../motrix_control/src/motrix_control/planning.py) to
[PickPlaceController](./controller.py). It must plan from the current arm state, account for the
payload, and return a trajectory in Piper joint order. See the [design](../../wiki/design/motion-control.md).
