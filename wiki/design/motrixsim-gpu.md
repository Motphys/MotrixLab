# MotrixSim Warp 后端架构设计

## 摘要

MotrixSim Warp 后端通过 `motrixsim-gpu` 在 NVIDIA CUDA 设备上执行物理仿真。环境前端的张量与物理数据使用同一设备。显式选择 `sim=motrixsim-warp` 时默认使用 CUDA。CPU 路径使用主机暂存缓冲，Warp 路径使用设备常驻视图和掩码执行。单进程与异步训练均按 `sim_device` 放置仿真数据。验收范围见 [MotrixSim Warp 后端实施与验收](../plan/motrixsim-gpu.md)。

---

## 1. 单一设备模型与后端解析契约

### 1.1 单一设备不变量（Single-Device Invariant）

- 后端按名称注册。训练侧根据 collector topology 放置环境，在构造与 rollout 的生命周期入口建立局部设备上下文。
- `ArrayRLEnv`（含 `DirectRLEnv` 与 `ManagerBasedRLEnv`）通过 `self.device` 暴露配置的 `torch.device`。环境生命周期张量、Manager 上下文与持久状态、动作输入、观测输出以及物理后端数据均驻留在同一 `self.device` 上，不拆分独立的“物理设备 vs 前端张量设备”双轴。
- `registry.make(..., sim=..., sim_device=...)` 与 `registry.resolve(..., sim=..., sim_device=...).make()` 在解析出的 Torch 设备上下文中执行完整的环境构造函数。直接使用环境类时，可用 `EnvBuildSpec(MyEnv, cfg, sim=...).make()` 进入相同的构造入口。[环境注册入口](../../motrix_env_core/src/motrix_env_core/registry.py)
- 使用 `registry.make(...)` 或 `spec.make(...)` 创建环境。调用方用 `with env.device_context():` 覆盖初始化、仿真交互和渲染器关闭。异步 collector 持有整个采集阶段的设备上下文，同进程交替仿真与学习的 trainer 或 adapter 在仿真执行段进入该作用域。

### 1.2 统一后端配置与工厂派发

- `EnvCfg` 基类统一定义 `backend: str | None = None`。`DirectRLEnv` 与 `ManagerBasedRLEnv` 优先使用显式名称，其次使用 `cfg.backend`。两者都省略时使用注册的默认后端。
- `motrix_env_core.sim.registry` 提供单点后端类解析入口：

```python
def get_sim_backend_type(name: str) -> type[SimBackend]: ...
```

- 后端发行包通过 entry point 注册零参数工厂。默认后端为 `motrixsim`；选择 GPU 仿真时指定 `sim=motrixsim-warp`。
- 环境通过以下签名构造具体后端 `(scene: SceneCfg, sim: SimCfg, num_envs: int, *, render: RenderConfig | None = None)`。基类 `SimBackend.__init__` 另接收仅限关键字的 `device: torch.device = torch.device("cpu")`。Warp 后端将当前构造上下文解析为具体的 CUDA 卡号后传给基类。

---

## 2. CPU 与 Warp 后端执行模型

Warp 包的 `runtime.py` 管理场景、流和物理步，并为每次读写编译建立设备和物理流作用域。`compiler.py` 构建 GPU 模型，`sim_data.py` 和 `write_compiler.py` 分别将声明绑定为独立的设备读写程序。CPU 和 Warp 复用 `motrix_env_motrixsim_common` 的主机侧场景、模型解析和渲染实现。

任务与前端层保持统一的声明式接口（`SimDataQuery`、`ModelQuery`、`SimWrite`、`EventTerm(mode="sim_reset")` 及 `DirectRLEnv` 生命周期钩子），底层物理后端按设备内存形态采用各自的原生执行模型：

| 维度 | CPU 后端（`MotrixSimBackend`） | Warp 后端（`MotrixSimWarpBackend`） |
| :--- | :--- | :--- |
| **底层数据形态** | C++ AoS 世界实例内存，跨语言边界访问需聚合拷贝 | Warp / CUDA SoA 批量设备数组（`gpu.SceneData`），天然与 Torch 共享显存 |
| **物理读取模型** | `mtx.query.QueryProgram` 将多字段打包拷贝至单一连续 Host NumPy Arena，暴露只读视图 | DOF、控制量、运动学和支持的传感器读数发布到设备上的持久快照。局部执行只刷新选中行 |
| **物理写入模型** | `mtx.write.WriteProgram` 持有 Host 暂存缓冲，单次 C++ 调用批量散射并归一化/刷新 FK | 普通写入使用暂存缓冲并保持行隔离。球关节四元数在设备端归一化 |
| **局部 Reset 粒度** | 主机提取 `env_ids = nonzero(done)`（`(K,)`），仅复位 `K` 个世界以节省标量开销 | Warp 后端按选中行写回这些世界的 DOF 和控制，再刷新整批运动学 |
| **流与计时边界** | `nullcontext`，CPU 单调时钟直接反映真实耗时 | 由 Torch 创建非阻塞物理流并交给 Warp 使用，以支持 CUDA Graph 捕获。`physics_stream()` 在后端操作边界与调用方 Torch 流交换事件；后端构造末尾调用 `capture_step` 预录物理 Graph，第一步不再承担录制开销。基准测试在控制步结束时同步设备，步内各阶段使用主机计时 |

### 2.1 读侧视图生命周期契约

- CPU 和 Warp 均以 `post_kinematics=True` 执行 `step_n`，使成功步进后的 link 位姿和速度与积分后的 DOF 对齐。Warp 预录 `capture_step` 时使用相同设置。
- 单个连续视图直接复制到快照。多字段或非连续列的整批读取使用 CUDA Graph，有 Triton 时通过 TorchInductor 编译发布操作，无 Triton 时直接捕获 Torch 操作。
- 读程序拥有已发布的快照。动作写入、仿真推进和复位后，已有视图保留上次发布的值，直至下一次整批或局部读取。
- `execute()` 发布整批，`execute(env_ids)` 仅发布选中行。摩擦和接触响应读取需要先取得整批设备快照。局部 reset 会刷新整批 FK，按行读取时，未选行仍保留上次发布的快照。若某行先前写入位姿时关闭了 FK，下一次整批读取可能提前看到该行更新后的运动学结果。框架不额外补偿这类观测时序差异。

### 2.2 写侧与掩码 Reset 契约

MotrixSim CPU 和 Warp 的写程序在 `reset=True` 时保留未显式写入的 mocap 位姿分量。需要恢复初始位姿的任务须在重置时同时写入位置和旋转。GPU SDK 的整批 `SceneData.reset()` 会恢复初始位姿，框架的按行重置不调用该接口。

手动调用 Direct 环境的 `reset(env_ids)` 时，在环境设备作用域内传入仿真设备上的一维 `torch.int64` 行号张量。

- 声明层继续使用 `SimWrite` 与 `SimResetTerm` 描述写入目标。
- Manager 将复位项的紧凑输出写入对应环境行，调用 `execute(env_ids)` 提交。Warp 后端在内部按需构造世界掩码。
- 后端持有模型、批量数据和物理流，读写编译器解析任务声明并绑定执行程序。按行重置由 Warp 写程序完成：写回所选世界的 DOF 位置、速度和控制值，再刷新整批运动学。与 CPU 写程序一致，只有 `reset=True, reset_overrides=True` 才恢复所选行已启用的参数覆盖默认值，再应用写程序中声明的覆盖。
- reset 写程序按行写回 DOF 位置、清零速度和控制量；标量清零使用 `index_fill_` / `zero_`，因为 `tensor[ids] = 0.0` 会把标量经主机上传并同步设备。
- Warp 在主机校验 CPU 行号的类型、形状和范围，写入还要求行号唯一。设备端行号由调用方保证有效，后端直接用于按行内核。
- 位置执行器的增益列由 SDK 的 `joint_slots_by_ctrl_index` 决定，覆盖普通关节和浮动基座。混合使用电机和位置伺服时，增益列可能与控制顺序不同。读写程序共用这份映射，直接访问 `SceneData.actuator_kp_overrides` 和 `actuator_damping_overrides`，写入在下一次物理步生效。
- 模型静态元数据（`SimModel`、`BodyModel`、`KinematicTree`、`HeightFieldGrid`）在 `SimModelCompiler` 编译期直接按目标 `device` 构造张量。

### Warp 后端的适配边界

| 功能 | 绑定或执行时的处理 |
| --- | --- |
| 局部重置、逐世界步进状态 | 1.1.0 通过 `step_n` 发布 `SceneData.step_result`。Lab 在物理流上把逐世界设备端位掩码写入 `engine_error_codes`，非零值进入已有的异常复位流程。SDK 的公开 reset 仍为整批，且保留 warm-start 状态。 |
| 传感器 | `SensorValuesQuery` 在编译时按名称绑定 `get_sensor_value` 返回的设备视图，按声明顺序拼接。当前 SDK 提供关节、site 和子树等读数，对接触、触觉、执行器力和射线相机没有对应的设备通道。场景中已声明但缺少通道时抛出 `NotImplementedError`。 |
| 碰撞、接触力与相机 | GPU 碰撞表只反映上一次物理步，无法查询刚写入的位姿。`link_wrenches` 是外力输入。批量射线接口缺少相机的几何体组筛选。当前位姿碰撞、净接触力和相机图像查询在编译期拒绝。 |
| 设备参数 | 位置执行器 kp 和阻尼、逐 DOF 的 armature、阻尼和摩擦损失使用设备数组读写。肌腱执行器没有增益列。球、胶囊、圆柱和盒支持逐世界尺寸覆盖。 |
| 参数限制 | 质量、质心的批量 setter 仍在 SDK 内往返主机，getter 只返回主机值。Warp 不绑定这些读写，也不以名义值代替有效值。GPU SDK 尚未提供等价的 link 惯量、执行器力范围和几何体局部位姿覆盖接口。 |

GPU 1.0.0 的逐项核实结论见 [MotrixSim Warp 后端实施与验收](../plan/motrixsim-gpu.md)。

在 RTX 5060 Ti 上用同一插销场景、初态和控制序列直接对照 SDK。GPU 1.0.0 在第 8 子步速度峰值达到
约 9.46 万，第 14 子步出现非有限值。GPU `1.0.1.dev143439+nightly` 的 15 个子步全程有限，速度峰值约
3.64。Lab 侧 `peg-insert` 的 2,048 世界随机动作验证跑完 310 个控制步，状态和奖励全程有限。

### 2.2.1 物理参数与外部载荷

几何体摩擦按滑动、扭转、滚动的顺序读写。局部写入摩擦时按选中世界合并。摩擦和接触响应读取时刷新 SDK 设备快照。接触响应由实际生效的弹簧系数反算，可能与写入值存在浮点差异。Torch 捕获期间，Warp 将临时数组的分配和释放登记到外层 CUDA Graph。接触响应和阻抗写入分别绑定设备上的 `geom_solref_overrides`、`geom_solimp_overrides`，只支持采用阻抗接触模型的碰撞几何体。无效输入按世界和几何体跳过整个向量。显式接触对沿用自己的接触参数。

重力是逐世界参数。持续外力与力矩是世界系下相对有效质心的六维输入，每个物理子步均生效。复位选中世界时总是清除其载荷，再应用本次声明的写入。物理参数仅在要求恢复覆盖默认值时重置。详见[物理参数随机化](physics-parameter-randomization.md)。

### 2.3 每世界接触预算

Warp 后端将 `SimCfg.max_contacts` 和 `SimCfg.max_contact_constraints` 传给 `SceneModel.from_cmodel`，分别配置每个世界的接触点和接触约束行容量。未指定时由 SDK 估算，凸包候选对容量由 SDK 管理。以下五个内置任务配置显式预留容量。

| 任务 | `max_contacts` | `max_contact_constraints` |
| --- | ---: | ---: |
| `franka-lift-cube` | 128 | 384 |
| `rm65_insert_peg`（与 `peg-insert` 共用配置） | 128 | 384 |
| `franka-open-cabinet` | 256 | 768 |
| `rm65-open-cabinet` | 256 | 768 |
| `shadow-hand-repose` | 256 | 768 |

一个三维摩擦接触点可展开为 3–4 条单边约束行。调整容量可能改变求解路径和数值结果。标定时使用任务默认环境批量，在随机探索、典型跌倒和稳定策略轨迹下检查接触峰值、逐世界引擎错误和峰值显存，为瞬时接触留出余量，避免溢出触发异常复位并改变训练样本分布。训练吞吐按稳定训练窗口内实际采集的环境步数除以窗口墙钟时间统计。

MotrixSim GPU 1.0.0 的纯物理探针在 1,024 个世界中对 `k1-walk-flat` 场景施加随机控制。SDK 默认容量从第 53 步起溢出并截断接触。设置为 `1024 / 4096` 时，单世界接触峰值达 746，仍有世界出现非有限状态。另一个使用默认容量的探针在 30 个球体重叠时触发非法访存，导致 CUDA 上下文失效。

这些探针只覆盖场景的物理步进。`k1-walk-flat` 的终止条件依赖当前位姿碰撞查询，Warp 后端在编译期拒绝该查询。将来支持该任务时，须用目标 SDK 和完整任务配置重新标定容量。

`motrixsim-gpu` 1.0.0 的 wheel 是严格 AOT 发行，`_aot/release_provenance.json` 的 `arch_list` 只有 80、86、89、120，即只带 `sm_80`、`sm_86`、`sm_89`、`sm_120` 的内核。1.1.0 与此前测试的 `1.0.1.dev143439+nightly` wheel 均包含 `sm_70`、`sm_75`、`sm_80`、`sm_86`、`sm_87`、`sm_89`、`sm_90`、`sm_100` 和 `sm_120` 产物。Lab 不另做架构校验。

### 2.4 与官方文档和 1.0.0 wheel 的历史接口核对

下表是逐项实测的结论（RTX 5060 Ti，`motrixsim-gpu` 1.0.0，Warp 1.17.0），脚本与日志在 `runs/benchmarks/3090-train-ok5zCd/warp-ab/docs-sync/`。

| 接口 | 1.0.0 实测 | Lab 的处理 |
| --- | --- | --- |
| `SceneModel.from_cmodel` 与 `Options` | `dt`、迭代次数、容差、重力随 CPU 模型带入 GPU 模型，11 个任务逐一相同；改迭代次数会改变耗时和数值。选项在录制 Graph 时固化：录制后再改不生效，`invalidate_bindings(data)` 之后才生效。GPU `model.options` 的写入会落到它所来自的 CPU 模型上。 | `SimCfg` 已生效，无需接线。预录 Graph 把固化时刻从第一步提前到构造；Lab 不在构造后改选项 |
| `capture_step` | 自身 3.4 ms（256 世界），不推进状态；之后 50 步与惰性录制逐位相同。进程内模块已加载时第一步 0.8–6.7 ms（惰性 3.5–11.0 ms）。新进程里第一步仍有 Torch 内核首次加载的开销（32–808 ms），与引擎无关 | 已接入：构造末尾预录 |
| `step_no_capture` | 慢 22 倍，结果与录制路径逐位相同；之后 `step()` 继续复用已录制的 Graph | 调试用，不在运行路径 |
| `invalidate_bindings` | 0.37 ms；下一步重新录制（3.2 ms），结果逐位相同 | 只在改选项后需要，Lab 未调用 |
| 碰撞表刷新 | 位姿写入后 `forward_kinematic`、`compute_high_level_data`、`SceneData.reset(model)` 都不刷新，只有物理步刷新；引擎在创建 `ContactQuery` 时刷新，复用的查询返回旧表；每次调用分配输出并同步设备一次（1024 世界约 50–65 µs），不能进入 CUDA Graph | 不满足当前姿态碰撞查询或接触点计数的契约，Warp 在编译期明确拒绝这两类查询 |
| `SceneData.reset(model)`、`apply_keyframe`、`keyframes` | 整批主机上传（3 次 memset、6 次 H2D），`reset` 额外恢复质量、质心、摩擦覆盖并保留 kp/kd；`apply_keyframe` 在关键帧没有 `qvel` 时不清速度。Lab 的 9 个场景都没有关键帧 | 不适用于按行 reset，未接 |
| 随机化 setter | 传设备数组仍走主机：质量、质心每次 1.8–1.9 ms，7 次拷贝、2 次整卡同步；kp、阻尼 0.17 ms；摩擦 0.10–0.13 ms。只接受 `(N,)`（质心 `(N, 3)`、摩擦标量或 `(N,)`），拒绝 Torch 张量 | kp、阻尼写设备数组；质量、质心、摩擦写入继续拒绝 |
| `get_sensor_values` | 每次调用新分配并逐传感器各启动一个内核，6 个传感器 155 µs；Lab 的持久视图加图内 `cat` 为 5 µs，数值逐位相同 | 不接，现有做法更快 |
| 逐世界状态 | 公开接口没有；内部 `contact_count` / `overflow` / `solver_iter_count` 读一次 6.5–14 µs 并同步 | 1.0.0 路径历史上填零。Lab 从 `SceneData.step_result` 复制逐世界状态。 |
| 求解器选项 | 默认 `auto` + `LEGACY` 已是最快：`dense` 慢 8–48%，大容量下要 70 GB 无法分配；`ISLAND` 流水线四足慢 1.6–1.75 倍，`k1-walk-flat` 与 `g1-walk-rough` 初始化失败。`set_solver_type` 的 `PGS` 与 `Jacobian` 耗时和数值都在运行间起伏之内 | 保持默认，只报告 |
| `gpu.ik` | `DlsSolver.solve` 在 franka 场景上报形状错误 `(4,9)` 对 `(4,16)`；文档标为 GPU 不支持 | 未用 |

GPU 1.0.0 的逐步主机审计与测量条件见[实施与验收](../plan/motrixsim-gpu.md)。

### 2.5 碰撞读数的新鲜度

`GeomPairCollidingQuery` 查询当前姿态的碰撞，CPU 支持在 reset 写入候选姿态后立即读取。Warp 的 `is_colliding` 仅返回上一个物理步的布尔值。`ContactSensor.found` 要求匹配接触点的总数，例如盒面接触平面时 CPU 可返回 4。Warp 在 `compile_reads` 阶段拒绝这两类查询。

---

## 3. RL 训练控制面与异构/同构拓扑对齐

### 3.1 训练设备与指标归约

- 环境指标沿用 `ArrayEnvState.process_metrics()` 的标量归约契约，读取 CUDA 张量的标量时会同步主机。
- SKRL Torch、SKRL JAX（通过 DLPack 在同卡传输动作与环境输出快照）、RSLRL 与同步 FastSAC 在用户指定索引卡 `sim_device=cuda:k` 且未显式指定算法侧 `device` 时，默认将训练设备共置到 `cuda:k`。

### 3.2 异步 FastSAC 拓扑与进程隔离

- **父进程零 CUDA 上下文不变量**：父进程先解析 worker 放置，再用首个 collector 的后端与设备探测环境规格。CUDA 探测在短生命周期的 spawn worker 中执行，只向父进程返回环境元数据。CUDA 上下文、Warp 流和 `GpuIpcTransitionRing` 槽位均在各自子进程中分配，训练 worker 通过 `StartupHandshake` 交换所需句柄。[FastSAC 异步训练设计](./fastsac-async-heterogeneous-trainer.md)
- **统一设备拓扑求解**：`resolve_async_trainer_topology` 同时接收 `learner_devices`、`collector_inference_device` 与 `sim_device`，确定每个 Collector 的 `(sim_device, infer_device, owner_learner)`。探测环境规格后，FastSAC 在同一拓扑上确定各通道的传输策略。

| 仿真设备请求 | 拓扑放置与传输行为 |
| :--- | :--- |
| `"cpu"` | 沿用 NUMA 本地 CPU 亲和性绑定；推理按 `collector_inference_device` 执行，经主机环或同卡 IPC 环送往所属 Learner。 |
| `"cuda"`（未指定卡号） | 每个 Collector 的仿真分片绑定到所属 Learner 所在 GPU；若推理也在该卡则全程设备内零主机中转（CUDA IPC Ring）。 |
| `"cuda:k"`（显式指定卡号） | 所有 Collector 仿真分片固定到 `cuda:k`；单 Learner 未显式绑卡时自动共置到 `cuda:k`，跨卡或主机环模式下 Collector 内部缓冲仍驻留 `cuda:k`，仅在跨设备边界做批量传输。默认按仿真与 Learner 是否同卡选择 IPC 或主机环。 |

### 3.3 运行记录、续训与回放

- `metadata.json` 记录 `sim` 与实际使用的 `sim_device`。异步 FastSAC 另存每个采集器的实际设备 `collector_sim_devices`。
- `mxlab play` 默认继承运行记录中的后端与设备。再次指定相同的 `sim` 会保留记录的设备。切换后端时使用新后端的默认设备，例如用 `sim=motrixsim` 在 CPU 回放 Warp 策略。显式传入的 `sim_device` 优先，例如 `sim_device=cuda:0` 将 Warp 回放切换到第 0 张卡。

---

## 4. Warp 后端的性能现状与剩余空间

### 4.1 GPU 1.0.0 的逐步开销实测

本节的四足行走数据来自 2026-12-05 的 Direct 任务。当前四足行走任务使用 Manager，需单独测量步耗时与同步开销。

- 物理步、整批读和写通道都在设备上；物理 Graph 在构造期预录，组合读项可走 CUDA Graph，单个原生读项直接发布快照。
- 归因（RTX 5060 Ti，1024–2048 世界）：`anymalc-walk-flat` 每步 2.16 ms，其中设备忙 0.81 ms；每步 179 次立即模式内核启动里适配器只占 3 次；`cartpole` 的 `env.step` 约 92% 是框架主机工作，四足约 64%–66%。`k1-walk-flat` 在随机探索状态下是物理瓶颈（站稳 2.5 ms/子步，随机 16.8 ms）。
- 适配器每步另有 5 次 Graph 回放和 3 次 `physics_stream()`（各约 18 µs）。不 reset 的步在 ±1% 内；每步都 reset 的 cartpole 在本次同步后快约 9%。

### 4.2 明显浪费性能的操作（按归属）

| 操作 | 归属 | 代价 |
| --- | --- | --- |
| 每步用 `torch.nonzero` 选择结束行，Manager 还会选择仅重置仿真的行 | 核心生命周期 | Direct 每步 1 次，Manager 每步 2 次；终止和截断共用结束行掩码 |
| 奖励、终止、观测的逐算子主机工作 | 任务代码 | anymalc 每步 160+ 次立即模式启动；`k1` 命令项的 `nonzero` 紧跟物理步，站稳时等待 6.7 ms |
| 四足 Direct 版本的 `_advance_phase` 每步校验配置 | 任务代码 | 每步 1 次同步、约 17 µs |
| reset 写程序约 50 个逐算子内核；按行 reset 也刷新整批 FK | 适配器 | 每个 reset 步约 0.2–0.3 ms；K 每步不同，未录 Graph |
| 历史探针中容量溢出导致非法访问 | 引擎 | CUDA 上下文失效时无法按行恢复 |

### 4.3 可借鉴或尚未覆盖的设计

有效参数缓存用于 CPU 读回。Warp 的执行器增益和阻尼查询直接绑定设备侧覆盖列。

- 已经借到的 CPU 思想：持久视图（对应设备持久快照）、写计划（对应写通道）、编译期常量（`SimModelCompiler` 按目标设备构造张量）。
- 可以继续借：
  - **构造期求值**：把每步重复的配置/常量校验与常量张量（如 `arange` 下标）搬到构造期，这和 CPU 把静态元数据放进 `model.others` 是同一个思路。
  - **按 K 分桶的 reset Graph**：K 每步不同，补齐行即可复用固定形状。
- MotrixSim GPU 文档中已经在用的做法（《主函数随机化》的批量 override 语义、《GPU API 快速参考》的接口与 AOT 架构、《性能优化》的容量与同步说明）：设备数组、批量 override、CUDA Graph、严格 AOT 内核、避免逐对象 setter、`capture_step` / `invalidate_bindings`。未采用的都有明确原因：`get_sensor_values` 每次新分配（155 µs 对现有持久视图 5 µs）、引擎自动容量估算会改变数值、`ISLAND`/`dense` 求解器更慢或显存不够、`step_no_capture` 仅用于调试。
- 原则：适配器不为任务能力引入主机往返；缺失的引擎能力等上游 bump 后再接入，不提前用主机侧机制模拟。

### 4.4 建议的下一步（按收益/风险排序）

| 建议 | 依据 | 预计收益 | 风险 |
| --- | --- | --- | --- |
| 评估合并 Manager 的结束行与仿真重置行选择 | 两次 `nonzero` 都需要同步 | 减少主机等待，收益需在 Manager 任务上实测 | 中，改核心生命周期 |
| 编译 Direct 任务的 step | anymalc 设备忙 0.81 / 2.16 ms | 实测不可行（2026-12-05，隔离工作树）：整步 `torch.compile` 失败（physics Graph / Generator）；只编 obs/transition 时 anymalc 的 launch 179→78，但每步 2.93→6.00 ms、出现 22 个重编译图；cartpole launch 不变且更慢。需要固定 obs 缓冲、去掉 dict 变更的重构，不属于“小改动” | 高 |
| reset 写程序按 K 分桶录 Graph | 每 reset 步约 50 个内核 | 每个 reset 步 0.2–0.3 ms | 中 |
| 合并 `EffectiveParameterCache.invalidate` 的两次 `any` | 每 reset 步 2 次同步 | 每个 reset 步少 1 次同步 | 低 |

以上都属于框架侧重构，需要另立设计；适配器本身不再增加主机往返。
