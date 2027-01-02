# Design

## 摘要

本目录保存已经形成的设计方案和架构说明。

## 文档列表

- [Benchmark CPU placement 实验入口](./benchmark-cpu-placement.md)：显式 opt-in 的八线程拓扑布局、进程级 pool 边界及 case affinity 生命周期。

- [MotrixSim Warp 后端架构设计](./motrixsim-gpu.md)
  定义单一设备模型（前端跟随后端设备）、统一后端工厂 `get_sim_backend_type(name)` 与 `EnvCfg.backend`、面向 GPU SoA 的零拷贝读视图与 `world_mask` 原生掩码写入/复位执行模型，以及 RL 单进程共置和异步 FastSAC 拓扑的设备对齐契约。
- [项目整体架构设计](./architecture.md)
  系统总体分层、核心原则（Model/Data/State 分离、环境与 RL 框架解耦、注册表驱动、配置层次继承）、仿真后端抽象、RL 框架集成方式和数据流总览。
- [机械臂运动规划与传统控制](./motion-control.md)
  定义控制器、规划器与轨迹跟踪的组合方式，以及原生场景访问和持物碰撞边界。
- [纯仿真、任务环境与 RL 环境分层](./environment-layers.md)
  定义 SimApp、任务与 RL 环境的边界，说明 EnvController 接入、仿真验证、闭环 Bench、共享执行逻辑和局部重置。
- [Manager 设计](./manager/index.md)
  Manager-based environment 的核心设计与开发指南，包括运行时边界、配置接口、term 数据契约、仿真数据查询和 action 所有权；[History Observation 与单帧传输契约](./manager/observation-history.md) 定义 stacked obs、按静态描述提取实际尾帧，以及 RL collector 组装不同 provider 单步传输数据的边界。
  192 核 EPYC 上 ManagerBasedRLEnv task kernel 加速比从桌面 4x 塌缩到 1.3x 的根因诊断：受控因子实验把损失分解为 NUMA 跨 node 远端内存（H1）、默认 omp 相对 tbb 的线程层劣势（H2）、每核内存带宽/主频硬件上限（H3）；H1/H2 可修（numactl 钉扎 + tbb + 线程数按 NUMA 拓扑），H3 是硬件上限，剩余差距只能靠减少 kernel 访存量。
- [ONNX 模型导出设计](./onnx-export.md)
  基于 `RlFramework`/`AgentProvider` capability 的统一 ONNX policy exporter：从 metadata-backed run 恢复不同训练后端的 deterministic policy，烘焙 observation normalization，并执行 ONNX Runtime parity validation。
- [Motrix Deploy 框架设计](./motrix-deploy.md)
  独立策略部署的组件职责、artifact 与配置所有权、控制生命周期、硬件交接和安全不变量，以及仿真与真机的扩展边界。
- [Deploy Runtime Command Input 分层设计](./deploy-command-input.md)
  面向 Go2 的最小 command input 抽象：部署侧 batch-first `PlanarVelocityCommand` 与 core keyboard/gamepad/constant bindings；四足训练侧由独立的 Manager command term 负责随机采样、standing 与步态。
- [RL 多算法架构设计](./rl-multi-algorithm-architecture.md)
  在 RL 集成层引入 `rllib/train_backend/algo` 正交维度的架构：配置注册表、`RlFramework`/`AgentProvider`、`TrainerContext` 与通用 runner、算法配置与模型/memory 工厂、run metadata、checkpoint manifest 与 play 自动发现，以及内置 framework 矩阵（skrl / rslrl / motrix）；明确 `motrix_rl` 控制平面与 `motrix_rl.contracts` 契约、三个 provider 插件包的单向依赖和 entry-point discovery 边界。
- [FastSAC 异构（Collector/Learner 分进程）训练器设计](./fastsac-async-heterogeneous-trainer.md)
  把仿真采样与网络训练拆到两进程、经共享内存交换数据的异构 FastSAC 训练器：统一注册为 `motrix.fastsac`，由 `algo.asynchronous` 选择执行拓扑，并包含 SPSC 有界背压 replay 环、update-to-data 比例治理、seqlock 双缓冲权重/normalizer 快照，以及进程生命周期与 checkpoint 兼容。
- [APPO 异步 actor–learner](./appo.md)
  定义 IMPACT/V-trace 目标、chunk/endpoint/timeout 契约、插件集成与 Go2 RSLRL 基准比较。
- [物理参数随机化](./physics-parameter-randomization.md)
  七项参数的 nominal/effective 查询、Manager reset 采样，以及通过中心二阶质量矩保证物理可实现性的惯性扰动。
- [训练随机性与 Seed 所有权](./randomness-and-seeding.md)
  定义 `ctx.rand` 的默认 Torch 流、训练根 seed 职责、SuperMimic 模型初始化/探索隔离，以及异步训练与 warm resume 的可复现性边界。
- [训练指标、日志与终端展示](./training-console.md)
  统一指标入口与 MetricsSink 协议、独立输出窗口、动态分组和摘要投影、阶段生命周期、计时与系统观测、worker 日志及 APPO/FastSAC 接入边界。
- [训练实时指标（Live Metrics）设计](./live-metrics.md)
  设置 `MOTRIX_METRICS_URL` 后训练进程把 `motrix.metrics/v1` 记录同时写入 `run_dir/metrics.jsonl` 并批量推送给兼容的 ingest 服务：公开协议（环境变量、记录格式、状态机、幂等、重试规则）、规范 key 与 FastSAC/SKRL/RSLRL 映射、控制平面 `MotrixLiveLogger` 与生命周期接入、失败语义与测试策略。
- [Framework / Task 配置分离设计](./framework-task-split.md)
  训练入口通过 Hydra task group 直接组合环境、算法与运行配置；外部应用使用自己的 Hydra config root，不维护 Python task registry 或额外 config-root 状态。
- [ConfigClass 配置装饰器设计](./configclass.md)
  定义标准 dataclass 兼容的配置装饰器语义：直接声明可变容器与嵌套配置默认值、逐实例深拷贝隔离、显式 `field()` 优先，以及类型检查和 Hydra/OmegaConf 兼容契约。
- [Scene / Robot 配置设计](./scene-model-config.md)
  使用字段式 `SceneAssetsCfg` 与 `SceneObjsCfg` 声明具名 asset 和有序 scene object，通过 `SceneVisualCfg` 配置全局视觉环境，并由可继承的 `StandardSceneCfg` 提供标准 skybox、地面、材质、贴图、haze 和方向光。
- [MotrixLab Motion NPZ Schema 设计](./motrixlab-motion-npz-schema.md)
  MotrixLab 自己的 WBT `.npz` 动作文件格式 v1：在 BeyondMimic 原生 schema 上加 `schema_version / joint_names / body_names / num_frames` 与 `ext_*` 扩展槽位，四元数约定切到 xyzw 与 MotrixSim 内部 API 对齐。提供通用 `MotrixMotion` loader、Holosoma/BeyondMimic → MotrixLab 一次性 converter、`scripts/motion/replay.py` 通用化。
- [多 Motion Clip 训练基础设施设计](./motion-multi-clip-infra.md)
  把 `WbtMotionCommand` 从"单 clip 假设"中解耦：数据平面 `MotionLibrary` 将多个 schema v1 npz 文件按任务序重排、按声明装载 `ext_` 通道并拼接为带逐帧 clip 边界（`frame_clip_end`）的全局帧轴，时间线平面由 `WbtMotionCommand` 原地泛化（hold/wrap 语义不变），课程平面第一版冻结现有 sampling 设定。
- [SuperMimic 外生条件项设计](./supermimic-exogenous-term.md)
  定义 SuperMimic 数据/想象层的 `ExogenousTerm`：与 `WorldStateTerm`/`WorldContextTerm` 对称的具名外生条件列（捕获来源、动态 transition schema 存储、`Constant`/`Counter` 想象推进规则），`CommandTerm` 保留环境侧生命周期职责；默认 0 维允许无参考动作任务接入。
- [用户文档 Envs 栏目设计](./user-docs-envs-part.md)
  在现有双语用户指南的 Tutorials 之后建立独立 `Envs` 一级栏目：明确 Environment、Robot、Training Task 与 Tutorial Workflow 的边界，基于 registry、双语 metadata 和 Hydra Task 配置自动生成 Env ID、description 与支持训练算法的 overview 表格，以 Whole Body Tracking、Humanoid Locomotion、Quadruped Locomotion 等任务主题组织环境，并通过先建导航、再统一页面、最后迁移文件的方式渐进落地。

- [ArrayRLEnv 回合边界与截断补值](./array-env-episode-boundaries.md)
  定义自动重置后的观测归属、终止优先级和训练端的截断补值语义。

## 使用说明

- 设计文档应优先放入对应主题目录，而不是直接平铺在本层。
- 新增或迁移文档时，需要同步更新本页以及对应子目录的 `index.md`。
