# 配置覆盖与调参

`QuadrupedWalkCfg` 直接声明完整的 `actions`、`observations`、`commands`、`events`、`rewards` 和 `terminations`。
具体机器人配置函数创建基础实例，再直接修改模型、名称映射和实际任务差异。
六个内置 preset 共用基础配方，再直接修改机器人接线、尺寸与地形差异。
修改配置实例中的真实 Manager 项即可，不需要另一份参数配方或长参数组装工厂。

## 1. 定义配置

以现有 Go2 平地配置为起点，直接调整真实声明：

```python
from motrix_env_core import registry
from motrix_env_core.manager.observations import UniformNoiseCfg

cfg = registry.make_env_config("go2-walk-flat")
cfg.actions["joints"].action_scale = 0.25
velocity = cfg.commands["velocity"].velocity
velocity.lower = (-0.5, -0.3, -0.8)
velocity.upper = (1.0, 0.3, 0.8)
velocity.resampling_seconds_range = (5.0, 10.0)
cfg.observations["policy"].terms["gyro"].noise = UniformNoiseCfg(amplitude=0.2)
cfg.observations["policy"].terms["gyro"].scale = 0.25
```

## 2. 控制与延迟

策略动作通过 `q_target = q_key_pose + action_scale * action` 生成目标角。增大 `action_scale`
会放大同一动作的物理响应，并反向缩小动作空间边界；默认姿态与 actuator 位置/力矩范围由机器人配置提供。
先确认默认姿态与关节范围，再结合 PD 响应调节尺度。

`scene.objs.robot.actuators` 是延迟的唯一配置源：每个执行器组用 `delay_min_lag` / `delay_max_lag`
声明控制步数，均为 `0` 时不延迟，均为 `1` 时固定延迟一步，`(0, 1)` 时每回合采样 0/1 步。
例如，为导入的执行器声明一组随机延迟（在组装场景前设置）：

```python
from motrix_env_core.config.scene.actuator import RefActuatorCfg

robot.actuators = {
    "walk": RefActuatorCfg(names=actuator_names, delay_min_lag=0, delay_max_lag=1),
}
```

机器人配置直接声明执行器组；延迟独立于随机化事件，它作用于执行器目标，观察和 action-rate 奖励中的动作历史始终是原始策略动作。
训练与部署须保持动作尺度、顺序及延迟假设一致。

## 3. 速度命令与步态

`cfg.commands["velocity"].velocity`（`VelocityCommandCfg`） 按机体坐标系 `[vx, vy, yaw_rate]` 配置命令（m/s、m/s、rad/s）。
内置默认各轴范围为 `[-1,1]`，`resampling_seconds_range=None` 表示回合内不重采样；非空时每个环境独立采样秒数计时，
在累计控制时间到期后的控制步重采样。先均匀采样，再可选替换为 `hard_cases`，最后应用站立概率。
`hard_case_curriculum` 以训练 iteration 为节点线性插值概率；时间轴来自控制步计数和
`hard_case_curriculum_steps_per_iteration`，不是 runner 的隐式 iteration 回调。

`standing_episode=True` 在 reset 时只抽一次是否站立，站立回合跨重采样始终为零命令；否则每次命令采样重新抽取。
当命令范数小于 `standing_threshold`，隐藏相位冻结，发布相位为零加对角偏移，而非四脚永远全零。
六个 preset 均使用范围 `[-1,1]`、站立概率 `0.1`、阈值 `0.1`、每 `10 s` 重采样。
扩大范围前应检查跟踪核、地形范围和 play/deploy 命令绑定是否仍位于训练分布内。

`commands["velocity"].gait_frequency` 的单位为 Hz；增大它缩短周期。`trot_pairs=((0,3),(1,2))` 使用 FL、FR、RL、RR 索引。
`cfg.commands["velocity"].swing_fraction` 决定摆动占比，支撑边界为 `1-swing_fraction`。
可选 `gait_schedule_enabled` 按命令速度调节频率和摆动比例，六个内置 preset 默认关闭。
这些参数只改变奖励参考，不直接生成足端控制轨迹。调频时同步检查抬脚高度及摆动时间。

## 4. 观察缩放与噪声

对受影响的原始信号，标准 Manager 执行：

$$
x_{obs}=s\,(x_{raw}+u\,amplitude),\qquad u\sim U(-1,1)
$$

噪声直接声明在每个 `FuncObservationCfg.noise=UniformNoiseCfg(amplitude=...)` 上；幅度直接使用该 `amplitude`。`noise=None` 或组的 `enable_corruption=False` 关闭噪声。policy 与 value 各自采样。
`term.scale` 控制信号尺度，命令三轴尺度位于 `terms["command"].params["scales"]`；value 线速度顺序由 `terms` 插入顺序决定。
增大尺度放大网络输入，减小尺度衰减输入；不改变仿真状态、命令或奖励。
训练观察为 policy 49 维、value 52 维；部署仅消费 49 维 policy 输入，必须复现尺度与分量顺序。
Go1 的关节观察、动作、默认角、reset 和奖励统一使用原生 FR、FL、RR、RL 顺序；足端/接触/相位仍为 FL、FR、RL、RR。
旧 Go1 checkpoint 不兼容，须重新训练；Go2/ANYmal-C 顺序不变。

## 5. 奖励调节

`cfg.rewards` 是真实的 `dict[str, FuncRewardCfg]`。直接调整 term 的 `weight` / `params`，删除条目即可禁用：

```python
cfg.rewards["tracking_ang_vel"].params["sigma"] = 0.05
cfg.rewards["similar_to_default"].weight = -0.03
```

执行器力读数须在 `scene.sensors` 中显式声明 `ActuatorForceSensorCfg`，并在奖励的 sensor query 中使用同一精确名称。
每个分项为 `raw * weight * ctrl_dt`，`state.reward_terms` 已含 dt；总奖励不作 positive clamp。
修改控制周期时，需同时检查控制响应、差分项与延迟秒数。

以下均为对应 `FuncRewardCfg.params` 中的键，而不是独立奖励配置类字段。

| term / 参数 | 调节重点 |
| --- | --- |
| `tracking_lin_vel.sigma` / `tracking_ang_vel.sigma` | 指数核分母，不再额外平方；线速度 `sigma` 仅控制非正向 vx，角速度 `sigma` 控制偏航跟踪 |
| `tracking_lin_vel.forward_sigma` / `lateral_sigma` | 必填分母，分别控制正向 vx / 所有 vy；各向同性时均显式设为 `sigma`，收紧某方向跟踪时减小对应分母 |
| `base_height.target` / `swing_feet_z.base_height_target` | 相对地面高度，m；与默认站立高度及初始 z 配合 |
| `swing_feet_z.target_foot_height` | 抬脚目标，m；结合腿长和地形，避免拖脚或超范围 |
| `swing_feet_z.height_sigma` | 高度奖励核尺度，计算中平方；越小容差越窄 |
| `swing_feet_z.penalty` | `True`（默认）使用世界 z 高度平方误差惩罚，配合负权重；`False` 改为相对机体高度指数核：须同时将 `weight` 改为正值并重新调节量级，此时使用 `height_sigma` 和 `base_height_target` |
| `similar_to_default.standing_gain` | 站立时姿态约束倍数；过大可能妨碍恢复 |
| `dof_acc.reduction` | `max` 约束峰值，`sum` 聚合全部关节 |

额外声明 `feet_spacing` term 时，在其 `params` 中提供 `default_feet_width` Tensor（前/后腿宽度，m）；
`base_com_position` term 则需 `default_base_com_forward_offset` Tensor（m）。
它们应来自未随机化名义站姿，不得把首次随机 reset 当作名义值；不属于配置基类的额外参数或 `FootState` 状态。

## 6. 随机化、地形与回放

随机化通过 `cfg.events` 中的 `sim_reset` 和 `interval` 事件声明；命令、出生位置和观察噪声各自独立。
kp/damping 按名义值乘比例，基座质量为 `nominal * scale + offset`；COM 加对称逐轴偏移。
摩擦只替换地面滑动分量，保留扭转/滚动分量；摩擦事件的 `params["high_traction_sampling"]=True` 使用 `sqrt(U)`
偏向高摩擦。逐渐扩大范围，并分别验证物理有效性与策略鲁棒性，不应仅因配置可构造就声称训练有效。

`events["push"].interval_range_s` 声明标准 pre-physics interval 秒数；push 覆盖世界 XY 速度并将 z 置零。
关闭 push 时，直接删除事件：

```python
del cfg.events["push"]
```
`spawn_xy_range>0` 时在出生点附近九点最高地形高度之上放置机器人；为零时使用配置位置，不额外查询抬高。
内置高度场为固定 seed `0`、`64 m × 64 m`、`320 × 320` 网格、`0.1 m` 高度尺度。
`max_episode_seconds` 默认 `20 s`，只产生时间截断；碰撞/倾倒规则由 preset 独立选择。
训练阈值直接配置在 `terminations["fallen"].params["minimum"]`；
Go2 部署导出同一阈值（默认 `0.5`）。导出要求使用标准 `fallen` 函数、`upvector` 传感器和 `minimum` 参数；缺失或不支持的声明会被拒绝。

`cfg.for_play()` 替换实际声明：关闭命令重采样与 hard-case、初始状态/物理随机化和 push，并清零执行器延迟；
出生位置采样仍保留。`cfg.for_play()` 去掉所有组的观察噪声，不修改原训练配置。
回放按精确名称移除任务拥有的 `"randomize_kp"`、`"randomize_damping"`、`"randomize_mass"` 和 `"push"` 事件，允许这些事件已经被删除。
回放还会更新名为 `"reset_state"` 的 `sim_reset` 事件和名为 `"velocity"` 的速度命令。其他自定义事件不受名称前缀影响，保持不变；如需自定义回放行为，应显式定义。
这不改变部署 artifact 中的观察和动作编码契约。
