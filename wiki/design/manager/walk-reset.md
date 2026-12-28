# Humanoid walk reset

## 摘要

Humanoid walk 的状态重置与动力学随机化是独立的 `sim_reset` 事件。每个数值函数只绑定自己消费的模型事实、静态采样范围和输出；模型解析与 compact reset 写入由 [Manager runtime](runtime.md) 统一负责。

## 配置与事件边界

任务层 `make_walk_events_cfg(robot, *, ground_geom, spawn_xy_range, randomization)` 返回完整的 `dict[str, FuncEventCfg]`。它在构建期显式组装机器人名称、地面、随机化开关与事件集合。

事件字典包含 `humanoid_state`，并按需求添加 `randomize_kp`、`randomize_damping`、`randomize_friction`、`randomize_link_mass`、`randomize_base_mass` 与 `randomize_base_com`。各随机项仅在全局 enabled 且自己的范围非退化时创建；退化范围不声明随机写入，也不采样或回写常量。`push` 由具体 preset 独立添加。完整任务工厂显式传入 ground 并绑定 terrain/friction 声明，不从 termination 反推资源，也不依赖 `__post_init__` 自动重绑；更换 robot 或 ground 时须重新组装对应消费项。地形变体只调整状态事件的出生范围，保留基础配置的其他随机化事件。

- `humanoid_state`：独立 initial base position/quaternion、initial joint positions、terrain grid、spawn range 和六个状态 Writes。
- `randomize_kp/damping`：全 scene 名义增益、scale range、对应 actuator Write。全 scene 是现有语义，额外实体的执行器仍参与；不隐式改为 robot-only。
- `randomize_friction`：ground 名义 friction、scale range、ground friction Write；三个 friction 分量共享每行一个比例。
- `randomize_link_mass`：非 base links 的名义 masses、scale range 和这些 links 的 mass Write。
- `randomize_base_mass`：base link 名义 mass、additive range 和单 link mass Write。
- `randomize_base_com`：base 名义 COM、每轴 noise 和单 link COM Write。

所有随机化始终从只读 nominal 计算，不读取上次 override，不累乘。

## 名称与质量选择

base engine 名来自 robot cfg 的 resolved base name。非 base links 使用 `LinkSelector` 的 local-name 正则负向匹配排除 cfg 的 local base name；不引入 selector exclusion API。`LinkMassQuery` 与 Write 都直接使用同一个 `LinkSelector`，不另声明 body 范围。查询与 Write 使用同一选择声明，因此顺序一致，两个质量事件不重叠。不向 MDP 暴露 model，也不在 MDP 手工 resolve。

## Reset 与地形语义

reset 函数收到的 `env_ids` 保持原始 N 批环境行号，写入 Tensor 为 K 紧凑行。普通 reset 与 sim-only reset 共用这些 events，不引入新生命周期。默认状态写 initial base pose、initial joint positions 与零速度。

spawn range 为零时保持默认 base position，不叠加 terrain 高度；正值时独立采样 world x/y，并在周围 ±0.15 m 的 3×3 九点格做 float64 terrain lookup，以最高点加 initial z 作为 base 高度。plane 与 rough terrain 共用 [terrain data](terrain-data.md) 的统一模型事实。
