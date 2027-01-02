# 四足导航

## 概述

通用四足导航任务驱动四足机器人前往平地上随机采样的目标位置和朝向。它以 Manager API 任务家族的
形式实现（`QuadrupedNavigationEnvCfg`）并按机器人注册；环境实现是共享的 `ManagerBasedRLEnv`，每个 preset
只提供机器人模型和动作缩放。

| Env ID | 机器人 | 动作缩放 | 回合上限 |
| ------ | ------ | -------- | -------- |
| `anymalc-navigation-flat` | ANYmal-C（12 关节） | 0.06 rad / 单位动作 | 7 s |
| `go2-navigation-flat` | Unitree Go2（12 关节） | 0.06 rad / 单位动作 | 7 s |

```{note}
本任务家族在迁移到 Manager API 后尚未重新生成演示媒体；本页面此前嵌入的 ANYmal-C 视频展示的是
已退役的带标记场景。
```

使用内置 APPO recipe 训练：

```bash
mxlab train task=anymalc-navigation-flat/motrix.appo
mxlab train task=go2-navigation-flat/motrix.appo
```

只查看不训练：

```bash
mxlab view env=anymalc-navigation-flat
```

---

## 任务描述

每次回合重置时，任务对每个环境采样：

- **出生点位置**：地面平面上 `[-10 m, 10 m] × [-10 m, 10 m]` 内均匀采样；
- **目标位置偏移**：相对出生点在 `[-5 m, 5 m] × [-5 m, 5 m]` 内均匀采样；
- **目标朝向**：绝对 yaw 在 `[-π, π]` 内均匀采样。

命令 term 根据当前基座位姿推导期望平面速度：指向目标的世界系方向按轴截断到 ±1 m 后旋转到基座
坐标系，航向误差（wrap 到 ±π）驱动期望偏航角速度，死区为 8°。这三个值（基座坐标系下的
`[vx, vy, wz]`）构成对外发布的 command，被观测和速度跟踪奖励消费。当距离低于 0.3 m 且航向误差
低于 15° 时目标视为**到达**。

物理参数（质量、摩擦、执行器增益）不做随机化；上述随机化仅属于任务随机化和初始状态随机化。

场景包含三个仅用于可视化的 mocap 标记（不参与碰撞与物理）：重置时放置在目标位姿的绿色箭头，
以及每控制步跟随机器人的两个航向箭头——绿色指示实际基座速度方向、蓝色指示期望导航方向；
速度低于 0.05 m/s 或已到达目标时，对应箭头回落到基座朝向，此时两箭头对齐。
航向箭头由 `mode="step"` 的事件 term 写入，与动作 ctrl 写合并在同一 pre-physics 写程序中执行，
且只在 play/view 时通过 `for_play()` 注入——训练配置不含 `events["heading_arrows"]` 键，但保留 `sim_reset` 事件，避免每步写入航向箭头。

## 动作空间

对全部 12 个关节做位置控制。每个执行器的动作界为对称形式：

$$
a_{\max} = \frac{\max(|q_{\text{lo}} - q_0|,\ |q_{\text{hi}} - q_0|)}{s}
$$

其中 `q_lo/q_hi` 是执行器控制限位，`q_0` 是默认姿态，`s` 是 preset 的动作缩放。施加的控制目标为
`q = q_0 + a · s`。因此动作空间是形状 `(12,)`、逐执行器边界的 `Box`，不是统一的 `[-1, 1]`。

## 观测空间

单个 `policy` 观测组；对 12 关节机器人总宽度为 53（= 17 + 3 × A）。

| 观测 | 维度 | 坐标系 | 缩放 / 噪声 | 含义 |
| ---- | ---- | ------ | ----------- | ---- |
| 基座线速度 | 3 | 基座 | × 2.0 | 基座线速度 |
| 基座角速度 | 3 | 基座 | × 0.25 | 陀螺仪式角速度 |
| 投影重力 | 3 | 基座 | — | 重力单位向量在基座坐标系下的投影 |
| 命令 | 3 | 基座 | — | 导航状态推导的期望 `[vx, vy, wz]` |
| 导航状态 | 5 | 混合 | ÷ 5、÷ π | 位置误差（2）、wrap 后航向误差、截断距离、到达标志 |
| 关节位置 | 12 | 关节 | × 1.0，噪声 `[0, 0.01)` | 相对默认姿态的偏差 |
| 关节速度 | 12 | 关节 | × 0.05，噪声 `[0, 0.1)` | 关节角速度 |
| 上一动作 | 12 | — | — | 当前步的原始策略动作 |

噪声为 `[0, amplitude)` 上的均匀采样，在缩放之后施加，仅存在于 policy 观测；没有独立的 critic 组。

## 奖励设计

每个 term 返回逐环境的标量；每步奖励为 `Σ weight × term × ctrl_dt`，其中 `ctrl_dt = 0.02 s`。

| 奖励项 | 计算 | 设计目的 |
| ------ | ---- | -------- |
| `tracking_lin_vel` | `exp(-‖v_cmd_xy − v_base_xy‖² / 0.25)` × 1.5 | 跟踪期望接近方向 |
| `tracking_ang_vel` | `exp(-(ω_cmd − ω_z)² / 0.25)` × 0.3 | 跟踪期望偏航角速度 |
| `approach` | `clip(min_distance − distance, ±1)` × 4.0 | 奖励向目标的推进 |
| `arrival` | 首次到达目标的那一帧给 `10.0` | 一次性到达信号 |
| `stop` | 到达后 `2·(0.8·exp(-(v_xy/0.2)²) + 1.2·exp(-(\|ω_z\|/0.1)⁴))` × 2.5 | 奖励在目标处站稳 |
| `penalty_lin_vel_z` | `-2.0 × v_z²` | 抑制竖直跳动 |
| `penalty_ang_vel_xy` | `-0.05 × (ω_x² + ω_y²)` | 抑制横滚/俯仰晃动 |
| `penalty_orientation` | `-0.2 × (g_x² + g_y² + (g_z + 1)²)` | 保持基座直立 |
| `penalty_ctrl` | `-1e-5 × Σ ctrl²` | 偏好较小的位置目标 |
| `penalty_action_rate` | `-0.001 × Σ Δa²` | 偏好平滑的动作 |
| `distance` | 负权重目标距离（配置 `-0.2`） | 在目标附近悬停时保持连续梯度 |
| `termination` | 失败终止帧 `-20` | 避免通过早摔逃离负向奖励 |

目标到达后期望速度被清零，因此跟踪奖励继续奖励稳定站姿而不是过冲。

## 终止与截断

| 类型 | 状态 | 条件 | 含义 |
| ---- | ---- | ---- | ---- |
| 基座接触 | `terminated` | 机器人 preset 指定的 geom 接触地面 geom | 跌倒或姿态失效 |
| 倾覆 | `terminated` | 相对直立方向的倾斜角 `atan2(‖g_xy‖, -g_z) > 75°`（倒立为 180°） | 侧翻 |
| 时间上限 | `truncated` | 回合达到 7 s 上限 | 非失败 |

## 重置逻辑

回合重置时 command reset hook 先采样该 lane 的出生点，并相对该出生点采样新目标。
`sim_reset` 事件随后将基座放到采样的出生点，姿态与高度取默认值，所有关节速度清零，关节回到默认
姿态。每个 lane 的目标偏移都定义在各自的出生坐标系中。重置不做动力学随机化。

## 配置

共享的 `QuadrupedNavigationEnvCfg` 拥有全部任务语义；新增机器人 preset 只需要一个
`QuadrupedRobotCfg` 场景条目和一个 `registry.envcfg` factory。主要配置项：

- `commands["navigation"]`：`spawn_xy_range`（默认 10.0）、`command_range`（目标偏移与 yaw 边界）、
  `position_threshold`（0.3 m）、`heading_threshold_deg`（15°）、`yaw_deadband_deg`（8°）；
- `commands["navigation"]` 还拥有可选的偏移范围课程（`offset_curriculum_start`、
  `offset_curriculum_seconds`，缩放系数发布为 `offset_range_scale` 指标）。默认关闭：
  同样本预算下从头全范围训练的对照效果更好；
- `rewards`：上表所列的逐项权重；
- `max_episode_seconds`、`ctrl_dt`、`sim.dt` 按 preset 设定；
- `terminations["colliding"].params["colliding"]` 使用 `GeomPairCollidingQuery` 声明接触关系：
  `first` 选择机器人 preset 指定的 geom，`second` 默认选择 `GeomSelector(entity="floor")`；
  新增机器人 preset 时应明确配置失败接触的 geom，不把基座 link 名当作 geom 名；
- `terminations["tilted"].params["tilt_limit_rad"]` 是倾倒终止阈值（默认 75° 对应的弧度值）。
