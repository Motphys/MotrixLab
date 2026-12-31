# Manager 设计

## 摘要

本目录集中保存 Manager-based environment 的核心设计与开发指南，包括运行时边界、任务配置、仿真后端和 query 编译。

## 文档列表

### 核心设计

- [Manager Runtime 设计](./runtime.md)
  ManagerBasedRLEnv 的运行时边界、配置到 term 的构造链路、step/reset 生命周期、[有状态奖励](./runtime.md#有状态奖励)等 term 协议和执行/性能约束。
- [环境分层](../environment-layers.md)
  非 RL 任务与 RL 环境如何共享 Manager 执行阶段，以及两者的上下文和重置语义。

### Simulator 集成

- [地形模型数据](./terrain-data.md)
  定义统一平地与 height-field 查询、只读数据及 sim 层插值计算契约。

- [构建期实体选择与 Sim Query](./typed-sim-inputs.md)
  #242 的 joint/link selector、joint Query term 数据绑定与编译性能边界。

- [Manager SimBackend 设计](./sim-backend.md)
  定义 backend-neutral SimBackend、模型查询、读写编译、reset 和 backend registry 边界。

### 专题设计

- [Walk reset 依赖拆分](./walk-reset.md)
  定义状态 reset 与各项动力学随机事件的独立输入、输出及任务组装边界。

- [执行器命令延迟](./actuator-delay.md)
  定义 core-owned control-step target delay、跨 physics substeps 的目标保持、reset backfill 与 backend 批量步进边界；当前 MotrixSim 已接入。

- [History Observation 与单帧传输契约](./observation-history.md)
  定义 group 级历史配置、step 返回 stacked obs 与按静态描述提取尾帧、回合重置与截断补值，以及 RL 侧 ring payload 组装、FastSAC 和 SuperMimic 的接入边界。
- [Term 自声明 Sim Query 设计](./term-required-queries.md)
  定义 term 通过 `SimDataQuery` 参数自声明 sim 数据需求、与任务声明合并的 key 单一属主规则，以及 resolver 到批量 sim 视图的映射。
- [IsaacLab ManagerCfg Adapter 设计](./isaaclab-manager-cfg-adapter.md)
  定义 IsaacLab-like ManagerCfg 到 MotrixLab native term/query 配置的适配边界；本文是目标设计，尚未表示全部 API 已实现。
- [Torch Manager 执行器设计](./torch-executor.md)
  定义 Torch 执行器（唯一数值执行器）的调度语义、批量 term ctx 约定与 resolver 分工。
- [训练随机性与 Seed 所有权](../randomness-and-seeding.md)
  `ctx.rand` 的默认 Torch 流、训练入口的 seed 职责、SuperMimic 模型初始化/探索隔离、观测噪声的共享随机消耗与恢复语义。

## 使用说明

- Manager 核心接口、运行时和数据契约的设计文档放在本目录。
- 具体任务设计、跨模块通用设计和性能实证仍放在上级 `design/` 目录。
- Manager 功能的实施计划放在 `wiki/plan/`，不与设计文档混放。
