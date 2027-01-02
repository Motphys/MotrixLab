# Environments

A MotrixLab Environment is a simulation task created through the Env Registry. It owns the scene, observations, actions and reset behavior. RL environments also provide rewards, termination and truncation signals. Environments are separate from reusable Robot models and from Training Tasks that select training algorithms and parameters.

Preview an environment without starting training:

```bash
mxlab view env=<env-id>
```

## Environment topics

-   [Basic Environments](basic/index.md)
-   [Ball Balance Environment](ball_balance.md)
-   [DM Control Suite](dm_control/index.md) (separate repository)
-   [Wuji MXLab](wuji/index.md) (Wuji Hand 2 dexterous manipulation, separate repository)
-   [Whole-Body Tracking](whole_body_tracking/index.md)
-   [Generic Humanoid Velocity-Tracking Environment](humanoid_velocity_tracking.md)
-   [Generic Quadruped Velocity-Tracking Environment](quadruped_velocity_tracking.md)
-   [Other Quadruped Locomotion Environments](quadruped_locomotion/index.md)
-   [Manipulation Environments](manipulation/index.md)

## Built-in environments

<!-- ENV_OVERVIEW_TABLE_START -->

<!-- This table is generated; do not edit this block manually. -->
| Poster | Env ID | Description | Training Algorithms |
| --- | --- | --- | --- |
| <img src="../../_static/images/poster/acrobot.jpg" alt="acrobot" width="240"> | `acrobot` | Swing up and balance an underactuated two-link robot. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/anymalc-navigation-flat.jpg" alt="anymalc-navigation-flat" width="240"> | `anymalc-navigation-flat` | Navigate ANYmal-C toward a target on flat ground. | `motrix.appo` |
| <img src="../../_static/images/poster/anymalc-walk-flat.jpg" alt="anymalc-walk-flat" width="240"> | `anymalc-walk-flat` | Track locomotion commands with ANYmal-C on flat ground. | `motrix.appo`, `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/anymalc-walk-rough.jpg" alt="anymalc-walk-rough" width="240"> | `anymalc-walk-rough` | Track walking commands with ANYmal-C on a procedural rough height field. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/bounce_ball.jpg" alt="bounce_ball" width="240"> | `bounce_ball` | Control a paddle to keep bouncing a table-tennis ball. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/cartpole.jpg" alt="cartpole" width="240"> | `cartpole` | Move a cart to keep an inverted pendulum upright. | `motrix.appo`, `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/cartpole-depth.jpg" alt="cartpole-depth" width="240"> | `cartpole-depth` | Balance the pole using two consecutive depth images. | `skrl.ppo` |
| <img src="../../_static/images/poster/dex-evt-walk-flat.jpg" alt="dex-evt-walk-flat" width="240"> | `dex-evt-walk-flat` | Control the Dex-EVT humanoid to walk on flat ground. | `motrix.fastsac` |
| <img src="../../_static/images/poster/dex-evt-walk-rough.jpg" alt="dex-evt-walk-rough" width="240"> | `dex-evt-walk-rough` | Control the Dex-EVT humanoid to walk over uneven terrain. | `motrix.fastsac` |
| <img src="../../_static/images/poster/dex-evt-wbt-dance.jpg" alt="dex-evt-wbt-dance" width="240"> | `dex-evt-wbt-dance` | Track a bundled dance reference motion with Dex-EVT. | `motrix.fastsac` |
| <img src="../../_static/images/poster/franka-lift-cube.jpg" alt="franka-lift-cube" width="240"> | `franka-lift-cube` | Control a Franka arm to grasp and lift a cube. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/franka-open-cabinet.jpg" alt="franka-open-cabinet" width="240"> | `franka-open-cabinet` | Control a Franka arm to grasp a handle and open a drawer. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/g1-29dof-wbt-largebox.jpg" alt="g1-29dof-wbt-largebox" width="240"> | `g1-29dof-wbt-largebox` | Track a large-box carrying reference motion with Unitree G1. | `motrix.fastsac` |
| <img src="../../_static/images/poster/g1-29dof-wbt-sbto005.jpg" alt="g1-29dof-wbt-sbto005" width="240"> | `g1-29dof-wbt-sbto005` | Track a robot-only carrying motion with randomized G1 dynamics. | `motrix.fastsac` |
| <img src="../../_static/images/poster/g1-walk-flat.jpg" alt="g1-walk-flat" width="240"> | `g1-walk-flat` | Track walking commands with Unitree G1 on flat ground. | `motrix.fastsac` |
| <img src="../../_static/images/poster/g1-walk-rough.jpg" alt="g1-walk-rough" width="240"> | `g1-walk-rough` | Track walking commands with Unitree G1 over uneven terrain. | `motrix.fastsac` |
| <img src="../../_static/images/poster/g1-wbt-backflip.jpg" alt="g1-wbt-backflip" width="240"> | `g1-wbt-backflip` | Track the bundled G1 backflip reference motion. | `motrix.fastsac` |
| <img src="../../_static/images/poster/g1-wbt-dance.jpg" alt="g1-wbt-dance" width="240"> | `g1-wbt-dance` | Track the G1 dance motion corpus with the manager-based environment. | `motrix.fastsac` |
| <img src="../../_static/images/poster/go1-stairs-terrain-walk.jpg" alt="go1-stairs-terrain-walk" width="240"> | `go1-stairs-terrain-walk` | Control Unitree Go1 to walk over stair terrain. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/go1-walk-flat.jpg" alt="go1-walk-flat" width="240"> | `go1-walk-flat` | Track walking commands with Unitree Go1 on flat ground. | `motrix.appo`, `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/go1-walk-rough.jpg" alt="go1-walk-rough" width="240"> | `go1-walk-rough` | Track walking commands with Unitree Go1 on a procedural rough height field. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/go2-navigation-flat.jpg" alt="go2-navigation-flat" width="240"> | `go2-navigation-flat` | Navigate Unitree Go2 toward a target on flat ground. | `motrix.appo` |
| <img src="../../_static/images/poster/go2-walk-flat.jpg" alt="go2-walk-flat" width="240"> | `go2-walk-flat` | Track walking commands with Unitree Go2 on flat ground. | `motrix.appo`, `motrix.fastsac`, `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/go2-walk-rough.jpg" alt="go2-walk-rough" width="240"> | `go2-walk-rough` | Track walking commands with Unitree Go2 on a procedural rough height field. | `motrix.appo`, `motrix.fastsac`, `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/k1-walk-flat.jpg" alt="k1-walk-flat" width="240"> | `k1-walk-flat` | Track walking commands with Booster K1 on flat ground. | `motrix.fastsac` |
| <img src="../../_static/images/poster/k1-walk-rough.jpg" alt="k1-walk-rough" width="240"> | `k1-walk-rough` | Track walking commands with Booster K1 over uneven terrain. | `motrix.fastsac` |
| <img src="../../_static/images/poster/k1-wbt-freekick.jpg" alt="k1-wbt-freekick" width="240"> | `k1-wbt-freekick` | Track a push-shot reference motion with Booster K1. | `motrix.fastsac` |
| <img src="../../_static/images/poster/microduck-ball-balance.jpg" alt="microduck-ball-balance" width="240"> | `microduck-ball-balance` | Balance on top of a basketball with Microduck. | `motrix.fastsac` |
| <img src="../../_static/images/poster/microduck-walk-flat.jpg" alt="microduck-walk-flat" width="240"> | `microduck-walk-flat` | Track walking commands with Microduck on flat ground. | `motrix.fastsac` |
| <img src="../../_static/images/poster/microduck-walk-rough.jpg" alt="microduck-walk-rough" width="240"> | `microduck-walk-rough` | Track walking commands with Microduck over uneven terrain. | `motrix.fastsac` |
| <img src="../../_static/images/poster/panda-blind-insertion.jpg" alt="panda-blind-insertion" width="240"> | `panda-blind-insertion` | Panda proprioceptive blind peg insertion (open asset baseline). | `rslrl.ppo` |
| <img src="../../_static/images/poster/panda-blind-insertion.jpg" alt="panda-blind-insertion-2mm" width="240"> | `panda-blind-insertion-2mm` | Panda blind insertion with socket offsets up to 2 mm. | `rslrl.ppo` |
| <img src="../../_static/images/poster/peg-insert.jpg" alt="peg-insert" width="240"> | `peg-insert` | Control RM65 to grasp, align, and insert a peg into a socket. | `motrix.fastsac`, `skrl.ppo` |
| <img src="../../_static/images/poster/pendulum.jpg" alt="pendulum" width="240"> | `pendulum` | Apply joint torque to swing up and balance a pendulum. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/piper-reach.jpg" alt="piper-reach" width="240"> | `piper-reach` | Six-axis Piper reaches and holds a random 3-D target. | `skrl.ppo` |
| <img src="../../_static/images/poster/rm65-open-cabinet.jpg" alt="rm65-open-cabinet" width="240"> | `rm65-open-cabinet` | Control RM65 to grasp a handle and open the cabinet's bottom drawer. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/rm65_insert_peg.jpg" alt="rm65_insert_peg" width="240"> | `rm65_insert_peg` | Control RM65 to grasp, align, and insert a peg into a socket. | `motrix.fastsac`, `skrl.ppo` |
| <img src="../../_static/images/poster/shadow-hand-repose.jpg" alt="shadow-hand-repose" width="240"> | `shadow-hand-repose` | Control a Shadow Hand to reorient a cube in-hand. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/stewart.jpg" alt="stewart" width="240"> | `stewart` | Keep a Stewart platform level without external disturbances. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/stewart-disturb-xy.jpg" alt="stewart-disturb-xy" width="240"> | `stewart-disturb-xy` | Recover and level a Stewart platform under XY disturbances. | `rslrl.ppo`, `skrl.ppo` |
| <img src="../../_static/images/poster/stewart-static.jpg" alt="stewart-static" width="240"> | `stewart-static` | Keep a Stewart platform level without external disturbances. | `rslrl.ppo`, `skrl.ppo` |

<!-- ENV_OVERVIEW_TABLE_END -->
