# 新增机器人任务

在配置函数中创建 `QuadrupedWalkCfg(scene=...)` 实例，再直接修改机器人所需的 Manager 声明。
该配置已提供完整观察、动作、命令、奖励、事件和终止组；无需派生任务配置类或复制环境实现。

推荐使用以下目录布局：

```text
motrix_robots/src/motrix_robots/
├── <robot>.py                    # QuadrupedRobotCfg 与默认关键姿态
└── assets/<robot>/               # 可跨任务复用的机器人资产

motrix_envs/src/motrix_envs/locomotion/quadruped/walk/
└── <robot>.py                    # 平地/粗糙地形配置与环境注册

configs/task/
├── <robot>-walk-flat/
│   ├── rslrl.ppo.yaml
│   └── skrl.ppo.yaml
└── <robot>-walk-rough/
    ├── rslrl.ppo.yaml
    └── skrl.ppo.yaml
```

## 1. 准备 `QuadrupedRobotCfg`

如果机器人已经列在[“内置机器人”](../../robots.md#内置机器人)中，可以直接通过 registry 创建配置：

```python
from motrix_env_core import registry

robot = registry.make_robot_config("go2")
```

否则，先按照[“定义新机器人”](../../robots.md#定义新机器人)准备资产和公共 `RobotCfg`，并让配置继承
`QuadrupedRobotCfg`。除模型、基座 link 和默认关键姿态外，还必须按前左、前右、后左、后右顺序声明四只脚用于接触
检测的 geom：

```python
from motrix_env_core.config import configclass
from motrix_env_core.config.scene import KeyPoseCfg, MjcfFileCfg
from motrix_robots.quadruped import QuadrupedLegCfg, QuadrupedLegsCfg, QuadrupedRobotCfg


@configclass(kw_only=True)
class MyQuadruped(QuadrupedRobotCfg):
    model: MjcfFileCfg = MjcfFileCfg(file=MY_ROBOT_ASSET_DIR / "robot.xml")
    base_link_name: str = "base"
    legs: QuadrupedLegsCfg = QuadrupedLegsCfg(
        front_left=QuadrupedLegCfg(contact_geom_name="FL_foot"),
        front_right=QuadrupedLegCfg(contact_geom_name="FR_foot"),
        rear_left=QuadrupedLegCfg(contact_geom_name="RL_foot"),
        rear_right=QuadrupedLegCfg(contact_geom_name="RR_foot"),
    )
    key_pose: KeyPoseCfg = KeyPoseCfg(
        joint_names=[...],
        poses={"default": [...]},
    )
```

四个 `contact_geom_name` 必须非空且互不相同。`key_pose.poses["default"]` 应给出稳定站立姿态；任务构造时，
动作的 `ActuatorSelector` 与相关 `JointSelector` 必须声明对应的策略顺序；每个 actuator 必须以对应 joint 为目标并提供有效控制范围。

足端依赖由 `command.py` 中的 `FootTrackingCfg` 组合在 `commands["velocity"].feet` 下，
包含 `contacts`、`feet_positions`、`world_positions`、`joint_velocity`、`num_joints` 和 `contact_force_threshold`。
`commands["velocity"].feet.num_joints` 默认是 `12`。其他关节数量须将它设为所选 joint 数量，
并同步核对动作 selector、默认姿态、观察与 reset 的 joint 绑定。基础配方还使用面向
12 关节的髋索引和 12 个执行器力 sensor；其他布局不能直接套用这些声明。

完成 robot registry 注册后，先独立预览模型：

```bash
mxlab view robot=<robot-config-id>
```

## 2. 提供任务传感器

共享环境需要以下状态：

| 状态                              | 数量与顺序                               | 用途                     |
| --------------------------------- | ---------------------------------------- | ------------------------ |
| 机体局部线速度、陀螺仪、Up-vector | 各一个 3 维 sensor                       | 观察、速度跟踪和倾倒检测 |
| 足端位置                          | 前左、前右、后左、后右各一个 3 维 sensor | 机体参考系中的摆动脚高度 |
| 足地接触                          | 前左、前右、后左、后右各一个             | 支撑与摆动接触奖励       |

场景中显式声明四个接触 sensor，并在 `commands["velocity"].feet.contacts` 中按 FL、FR、RL、RR 顺序绑定其精确 engine 查询。
共享配置的默认名称是 `front_left_contact`、`front_right_contact`、`rear_left_contact`、`rear_right_contact`。
如使用力阈值，sensor 必须为 `netforce` 且前两通道依次为 `found`、`force`；在 `commands["velocity"].feet.contact_force_threshold` 中设置阈值。
执行器力读数同样通过场景 `ActuatorForceSensorCfg` 显式提供，不通过奖励名称推断资源。

MJCF 已有 sensor 使用 `SensorSelector(names=(robot.resolve_name("gyro"),)).values`；场景新建 sensor 使用其精确名称，
例如 `SensorSelector(names=("upvector",)).values`。没有 local/scene 名称 fallback。
若资产缺少状态，参考 `AnymalCWalkSensorsCfg` 在场景中添加 `FrameSensorCfg`。
足端 `framepos` 必须以机体或 IMU site 为参考；名称不同时，应同步覆盖观察 term、奖励 params、命令足端查询及倾倒 term 的绑定。

## 3. 定义平地环境配置

下例展示配置函数入口；`make_scene()` 返回包含新机器人、地面与显式 sensor 声明的 `QuadrupedSceneCfg`。
例子只适用于沿用默认名称与顺序的模型；不同名称须按上一节调整所有消费者。

```python
from motrix_env_core import registry
from motrix_env_core.rl.manager.env import ManagerBasedRLEnv
from motrix_envs.locomotion.quadruped.walk.cfg import QuadrupedWalkCfg, QuadrupedSceneCfg


def make_scene() -> QuadrupedSceneCfg:
    # Declare robot, floor, and the task's exact sensor resources here.
    ...


@registry.envcfg("<robot>-walk-flat")
def make_robot_walk_flat_cfg() -> QuadrupedWalkCfg:
    cfg = QuadrupedWalkCfg(scene=make_scene())
    cfg.actions["joints"].action_scale = 0.25
    cfg.commands["velocity"].feet.num_joints = len(cfg.scene.objs.robot.key_pose.joint_names)
    # Adjust the real queries and groups here for this robot's names and layout.
    return cfg
```

每份配置实例都有独立声明。按需修改 `actions["joints"].action_scale`、`commands["velocity"].velocity`、
观察 `terms`、奖励 `weight` / `params`、reset 参数和终止项。
reset term 的 `params["initial_position"]` 应与机器人站姿匹配；如启用 `base_height`，也须调整其 `target`。
基础配置已声明 13 个奖励项、4 个 netforce 接触 sensor 和 12 个执行器力 sensor；须与新模型接线逐项匹配。
`for_play()` 保留自定义物理随机化事件；应显式定义它们的回放行为。
名义脚宽或 COM 参考直接进入对应奖励 params，不放在 command 状态中。

## 4. 派生粗糙地形配置

在配置函数中创建基础实例并设置场景：使用 `QuadrupedWalkTerrainSceneAssetsCfg` 与
`HFieldTerrainCfg(hfield="terrain", material="mat_ground")`，并将 reset term 的 `spawn_xy_range` 设为所需范围。
内置同一机器人的平地与粗糙地形配置共用配方，仅地形与出生范围不同。
内置高度场为固定 seed `0`、`64 m × 64 m`、`320 × 320` 网格、`0.1 m` 高度尺度。
自定义高度场应保留 `floor` geom 或同步更新奖励、reset 与接触查询，验证出生高度和机体高度奖励。

## 5. 注册共享环境实现

在同一个模块中将 Env ID 绑定到 `ManagerBasedRLEnv`：

```python
registry.env("<robot>-walk-flat")(ManagerBasedRLEnv)
registry.env("<robot>-walk-rough")(ManagerBasedRLEnv)
```

随后将新模块纳入内置注册加载路径。
独立 package 的发布方式见[环境注册](../../tutorial/building_envs/direct_env.md#环境注册)；此处注册的是 Manager 环境，不是 Direct 子类。
`registry.env(...)` 与 `@registry.envcfg(...)` 的 ID 必须完全一致；只提供平地配置时，只注册平地 Env ID。

## 6. 增加训练配置

为每个需要训练的 Env ID 建立 `configs/task/<env-id>/`。以下是 RSL-RL PPO 的最小任务选择部分：

```yaml
defaults:
    - /algo_base@algo: rslrl.ppo
    - _self_
task:
    env: <robot>-walk-flat
    rllib: rslrl
    algo: ppo
num_envs: 1024
play_num_envs: 16
```

SKRL 配置选择 `/algo_base@algo: skrl.ppo`，并将 `task.rllib` 设为 `skrl`。粗糙地形配置可以继承同一机器人的
平地训练配置，只覆盖 `task.env`。

## 7. 验证

建议按以下顺序验证：

```bash
mxlab view robot=<robot-config-id>
mxlab view env=<robot>-walk-flat
mxlab view env=<robot>-walk-rough
mxlab train task=<robot>-walk-flat/rslrl.ppo
```

预览时重点检查默认姿态、动作方向、四脚接触、足端位置参考系和粗糙地形出生高度。
